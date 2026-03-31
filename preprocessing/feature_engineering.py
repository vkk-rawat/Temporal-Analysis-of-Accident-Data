from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.strtree import STRtree

from preprocessing.utils import cyclical_encoding, load_holiday_dates, normalize_series


SEVERITY_TO_SCORE = {
    "fatal": 3.0,
    "grievous": 2.0,
    "serious": 2.0,
    "minor": 1.0,
    "property_damage_only": 0.5,
    "unknown": 0.0,
}

WEATHER_COLUMNS = ["temperature", "rainfall", "visibility", "humidity"]


def aggregate_accidents_to_time_buckets(
    accidents: gpd.GeoDataFrame,
    node_ids: list[int],
    time_window: str = "1D",
) -> pd.DataFrame:
    frame = accidents.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["severity_score"] = frame["severity"].map(SEVERITY_TO_SCORE).fillna(0.0)
    frame["fatal_flag"] = (frame["fatality_count"].fillna(0) > 0).astype(int)

    grouped = frame.groupby(
        [pd.Grouper(key="timestamp", freq=time_window), "node_id"],
        observed=True,
    ).agg(
        accident_count=("accident_id", "count"),
        mean_severity=("severity_score", "mean"),
        fatal_count=("fatal_flag", "sum"),
    )

    if grouped.empty:
        raise ValueError("No accidents were available after aggregation. Check timestamps and spatial assignment.")

    all_times = pd.date_range(
        grouped.index.get_level_values("timestamp").min(),
        grouped.index.get_level_values("timestamp").max(),
        freq=time_window,
    )
    full_index = pd.MultiIndex.from_product([all_times, node_ids], names=["timestamp", "node_id"])
    panel = grouped.reindex(full_index, fill_value=0).reset_index()
    panel["mean_severity"] = panel["mean_severity"].fillna(0.0)
    return panel


def load_weather_timeseries(csv_path: str | Path, time_window: str = "1D") -> pd.DataFrame:
    if not Path(csv_path).exists():
        return pd.DataFrame(0.0, index=pd.DatetimeIndex([], name="timestamp"), columns=WEATHER_COLUMNS)

    frame = pd.read_csv(csv_path)
    frame.columns = [column.strip().lower() for column in frame.columns]
    if "timestamp" not in frame.columns:
        raise ValueError("Weather CSV must contain a 'timestamp' column.")

    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    for column in WEATHER_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan

    aggregated = (
        frame.groupby(pd.Grouper(key="timestamp", freq=time_window))[WEATHER_COLUMNS]
        .mean()
        .sort_index()
    )
    return aggregated


def build_calendar_features(
    timestamps: pd.DatetimeIndex,
    holiday_csv: str | Path | None = None,
) -> pd.DataFrame:
    timestamps = pd.DatetimeIndex(timestamps, name="timestamp")
    holiday_dates = load_holiday_dates(holiday_csv)

    base = pd.DataFrame(index=timestamps)
    base["is_weekend"] = (timestamps.dayofweek >= 5).astype(int)
    base["is_holiday"] = timestamps.normalize().isin(holiday_dates).astype(int)

    hour_encoding = cyclical_encoding(pd.Series(timestamps.hour, index=timestamps), 24, "hour")
    weekday_encoding = cyclical_encoding(pd.Series(timestamps.dayofweek, index=timestamps), 7, "weekday")
    month_encoding = cyclical_encoding(pd.Series(timestamps.month - 1, index=timestamps), 12, "month")
    return pd.concat([base, hour_encoding, weekday_encoding, month_encoding], axis=1)


def merge_external_features(
    panel: pd.DataFrame,
    weather: pd.DataFrame,
    holiday_csv: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    timestamps = pd.DatetimeIndex(sorted(panel["timestamp"].unique()), name="timestamp")
    calendar = build_calendar_features(timestamps, holiday_csv)

    if weather.empty:
        weather = pd.DataFrame(0.0, index=timestamps, columns=WEATHER_COLUMNS)
    else:
        weather = weather.reindex(timestamps).interpolate(limit_direction="both").ffill().bfill().fillna(0.0)

    external = pd.concat([weather, calendar], axis=1).reset_index()
    merged = panel.merge(external, on="timestamp", how="left")
    return merged, external


def build_static_node_features(
    intersections: gpd.GeoDataFrame,
    graph: nx.MultiDiGraph,
) -> tuple[pd.DataFrame, list[str]]:
    node_ids = set(intersections["node_id"].tolist())
    undirected = graph.to_undirected()
    edge_lengths: dict[int, list[float]] = defaultdict(list)
    highway_counts: dict[int, Counter[str]] = defaultdict(Counter)

    for source, target, data in undirected.edges(data=True):
        for node_id in (source, target):
            if node_id not in node_ids:
                continue
            edge_lengths[node_id].append(float(data.get("length", 0.0)))
            highway = data.get("highway", "unknown")
            if isinstance(highway, (list, tuple)):
                highway = highway[0]
            highway_counts[node_id][str(highway)] += 1

    tree = STRtree(intersections.geometry.tolist())
    nearby_counts = []
    for point in intersections.geometry:
        nearby_counts.append(max(len(tree.query(point.buffer(250.0))) - 1, 0))

    features = intersections[["node_id", "degree", "street_count", "geometry"]].copy()
    features["mean_edge_length_m"] = features["node_id"].map(
        lambda node_id: float(np.mean(edge_lengths[node_id])) if edge_lengths[node_id] else 0.0
    )
    features["primary_ratio"] = features["node_id"].map(
        lambda node_id: highway_counts[node_id]["primary"] / max(sum(highway_counts[node_id].values()), 1)
    )
    features["nearby_intersections_250m"] = nearby_counts
    features["x_coord_m"] = features.geometry.x
    features["y_coord_m"] = features.geometry.y

    feature_columns = []
    for column in [
        "degree",
        "street_count",
        "mean_edge_length_m",
        "primary_ratio",
        "nearby_intersections_250m",
        "x_coord_m",
        "y_coord_m",
    ]:
        normalized_name = f"{column}_norm"
        features[normalized_name] = normalize_series(features[column].astype(float))
        feature_columns.append(normalized_name)

    return features.drop(columns="geometry"), feature_columns


def prepare_model_arrays(
    panel: pd.DataFrame,
    static_nodes: pd.DataFrame,
    adjacency: np.ndarray,
    prediction_horizon: int = 1,
) -> dict[str, np.ndarray]:
    panel = panel.sort_values(["node_id", "timestamp"]).copy()
    grouped = panel.groupby("node_id", group_keys=False)
    panel["rolling_count_3"] = grouped["accident_count"].transform(lambda series: series.rolling(3, min_periods=1).mean())
    panel["rolling_count_7"] = grouped["accident_count"].transform(lambda series: series.rolling(7, min_periods=1).sum())
    panel["rolling_severity_3"] = grouped["mean_severity"].transform(lambda series: series.rolling(3, min_periods=1).mean())
    panel["future_accident_count"] = grouped["accident_count"].shift(-prediction_horizon)
    panel["label"] = (panel["future_accident_count"].fillna(0.0) > 0.0).astype(np.float32)
    panel = panel.dropna(subset=["future_accident_count"]).copy()

    node_ids = static_nodes["node_id"].tolist()
    timestamps = pd.DatetimeIndex(sorted(panel["timestamp"].unique()))
    dynamic_features = [
        "accident_count",
        "fatal_count",
        "mean_severity",
        "rolling_count_3",
        "rolling_count_7",
        "rolling_severity_3",
    ]
    external_features = [
        "temperature",
        "rainfall",
        "visibility",
        "humidity",
        "is_weekend",
        "is_holiday",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "month_sin",
        "month_cos",
    ]

    indexed = panel.set_index(["timestamp", "node_id"]).sort_index()

    def _stack_feature_columns(feature_names: list[str]) -> np.ndarray:
        matrices = []
        for feature in feature_names:
            matrix = (
                indexed[feature]
                .unstack("node_id")
                .reindex(index=timestamps, columns=node_ids)
                .fillna(0.0)
                .to_numpy(dtype=np.float32)
            )
            matrices.append(matrix)
        return np.stack(matrices, axis=-1)

    dynamic = _stack_feature_columns(dynamic_features)
    labels = (
        indexed["label"]
        .unstack("node_id")
        .reindex(index=timestamps, columns=node_ids)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    external_by_time = (
        panel.groupby("timestamp")[external_features]
        .first()
        .reindex(timestamps)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )
    external = np.repeat(external_by_time[:, None, :], len(node_ids), axis=1)

    static_feature_columns = [column for column in static_nodes.columns if column != "node_id"]
    static_matrix = (
        static_nodes.set_index("node_id")
        .reindex(node_ids)[static_feature_columns]
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    return {
        "dynamic": dynamic,
        "external": external,
        "static": static_matrix,
        "labels": labels,
        "adjacency": adjacency.astype(np.float32),
        "node_ids": np.asarray(node_ids),
        "timestamps": np.asarray(timestamps.strftime("%Y-%m-%dT%H:%M:%S"), dtype="U19"),
        "dynamic_feature_names": np.asarray(dynamic_features),
        "external_feature_names": np.asarray(external_features),
        "static_feature_names": np.asarray(static_feature_columns),
    }
