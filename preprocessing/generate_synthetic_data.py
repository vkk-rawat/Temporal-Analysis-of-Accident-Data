from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon

from preprocessing.utils import ensure_parent_dir, load_config


HOTSPOTS = [
    {"name": "Park Street", "lon": 88.3528, "lat": 22.5531, "weight": 1.35, "road_type": "arterial"},
    {"name": "Esplanade", "lon": 88.3539, "lat": 22.5645, "weight": 1.15, "road_type": "primary"},
    {"name": "AJC Bose Road", "lon": 88.3662, "lat": 22.5415, "weight": 1.20, "road_type": "arterial"},
    {"name": "Maidan Edge", "lon": 88.3424, "lat": 22.5539, "weight": 0.95, "road_type": "secondary"},
    {"name": "Sealdah Connector", "lon": 88.3697, "lat": 22.5675, "weight": 1.10, "road_type": "primary"},
]

COLLISION_TYPES = ["rear_end", "side_impact", "pedestrian", "two_wheeler", "single_vehicle"]
SEVERITY_LEVELS = ["minor", "serious", "fatal"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic Kolkata-style accident and weather data.")
    parser.add_argument("--config", default="configs/kolkata_smoke_test.yaml", help="Path to experiment config.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic generation.")
    parser.add_argument("--start-date", default="2024-01-01", help="Start date for synthetic data.")
    parser.add_argument("--end-date", default="2024-10-31", help="End date for synthetic data.")
    return parser.parse_args()


def build_boundary() -> gpd.GeoDataFrame:
    polygon = Polygon(
        [
            (88.3360, 22.5360),
            (88.3820, 22.5360),
            (88.3820, 22.5845),
            (88.3360, 22.5845),
            (88.3360, 22.5360),
        ]
    )
    return gpd.GeoDataFrame(
        {"region_name": ["Central Kolkata Synthetic Study Area"]},
        geometry=[polygon],
        crs="EPSG:4326",
    )


def generate_weather(date_index: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for date in date_index:
        day_of_year = int(date.dayofyear)
        month = int(date.month)
        monsoon = month in {6, 7, 8, 9}
        weekend = int(date.dayofweek >= 5)

        temperature = 29.0 + 5.5 * np.sin(2.0 * np.pi * (day_of_year - 40) / 365.0) + rng.normal(0.0, 1.2)
        baseline_rain = 18.0 if monsoon else 4.5
        rainfall = max(0.0, rng.gamma(shape=1.8 if monsoon else 1.2, scale=baseline_rain / 2.3))
        humidity = np.clip(62.0 + 18.0 * monsoon + 0.18 * rainfall + rng.normal(0.0, 5.0), 40.0, 98.0)
        visibility = np.clip(7.5 - 0.08 * rainfall - 0.02 * humidity + rng.normal(0.0, 0.7), 1.0, 10.0)
        if weekend:
            visibility = min(10.0, visibility + 0.15)

        rows.append(
            {
                "timestamp": date,
                "temperature": round(float(temperature), 3),
                "rainfall": round(float(rainfall), 3),
                "visibility": round(float(visibility), 3),
                "humidity": round(float(humidity), 3),
            }
        )
    return pd.DataFrame(rows)


def choose_hotspot(
    rng: np.random.Generator,
    rainfall: float,
    weekend: int,
    holiday: int,
    hour: int,
) -> dict[str, float | str]:
    weights = []
    for hotspot in HOTSPOTS:
        weight = hotspot["weight"]
        if hotspot["name"] in {"Park Street", "Esplanade"} and hour in {8, 9, 10, 17, 18, 19}:
            weight *= 1.35
        if hotspot["name"] == "Maidan Edge" and weekend:
            weight *= 1.25
        if hotspot["name"] == "Sealdah Connector" and rainfall > 15.0:
            weight *= 1.20
        if holiday and hotspot["name"] in {"Park Street", "Maidan Edge"}:
            weight *= 1.10
        weights.append(weight)

    probabilities = np.asarray(weights, dtype=float)
    probabilities = probabilities / probabilities.sum()
    return HOTSPOTS[int(rng.choice(len(HOTSPOTS), p=probabilities))]


def sample_timestamp_for_day(rng: np.random.Generator, date: pd.Timestamp) -> pd.Timestamp:
    hour = int(rng.choice([7, 8, 9, 10, 12, 13, 14, 17, 18, 19, 20, 22], p=[0.04, 0.10, 0.12, 0.07, 0.05, 0.05, 0.05, 0.16, 0.17, 0.10, 0.05, 0.04]))
    minute = int(rng.integers(0, 60))
    second = int(rng.integers(0, 60))
    return pd.Timestamp(date) + pd.Timedelta(hours=hour, minutes=minute, seconds=second)


def sample_point_within_boundary(
    rng: np.random.Generator,
    hotspot_lon: float,
    hotspot_lat: float,
    boundary_polygon: Polygon,
) -> Point:
    for _ in range(100):
        lon = float(rng.normal(hotspot_lon, 0.00145))
        lat = float(rng.normal(hotspot_lat, 0.00125))
        point = Point(lon, lat)
        if boundary_polygon.covers(point):
            return point
    return boundary_polygon.representative_point()


def generate_holidays(date_index: pd.DatetimeIndex) -> pd.DataFrame:
    candidate_dates = pd.to_datetime(
        [
            "2024-01-26",
            "2024-03-25",
            "2024-04-17",
            "2024-05-01",
            "2024-08-15",
            "2024-10-02",
            "2024-10-12",
        ]
    )
    valid = candidate_dates[(candidate_dates >= date_index.min()) & (candidate_dates <= date_index.max())]
    return pd.DataFrame({"date": valid.strftime("%Y-%m-%d")})


def severity_from_context(
    rng: np.random.Generator,
    rainfall: float,
    visibility: float,
    hour: int,
) -> str:
    score = 0.12
    score += 0.10 if rainfall > 20.0 else 0.0
    score += 0.08 if visibility < 4.0 else 0.0
    score += 0.06 if hour >= 21 or hour <= 5 else 0.0
    draw = rng.random()
    if draw < score * 0.22:
        return "fatal"
    if draw < score + 0.25:
        return "serious"
    return "minor"


def generate_accidents(
    date_index: pd.DatetimeIndex,
    weather: pd.DataFrame,
    holidays: pd.DataFrame,
    boundary: gpd.GeoDataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    holiday_dates = set(pd.to_datetime(holidays["date"]).dt.normalize())
    boundary_polygon = boundary.geometry.iloc[0]
    rows = []
    accident_id = 1

    for row in weather.itertuples(index=False):
        date = pd.Timestamp(row.timestamp)
        rainfall = float(row.rainfall)
        visibility = float(row.visibility)
        humidity = float(row.humidity)
        weekend = int(date.dayofweek >= 5)
        holiday = int(date.normalize() in holiday_dates)
        monsoon = int(date.month in {6, 7, 8, 9})

        lambda_accidents = 8.0 + 0.14 * rainfall + 2.0 * weekend + 1.2 * holiday + 1.4 * monsoon
        num_accidents = int(max(4, rng.poisson(lam=lambda_accidents)))

        for _ in range(num_accidents):
            timestamp = sample_timestamp_for_day(rng, date)
            hotspot = choose_hotspot(rng, rainfall=rainfall, weekend=weekend, holiday=holiday, hour=timestamp.hour)
            point = sample_point_within_boundary(
                rng,
                hotspot_lon=float(hotspot["lon"]),
                hotspot_lat=float(hotspot["lat"]),
                boundary_polygon=boundary_polygon,
            )
            severity = severity_from_context(rng, rainfall=rainfall, visibility=visibility, hour=timestamp.hour)
            fatality_count = 1 if severity == "fatal" else 0
            injury_count = int(fatality_count + rng.integers(1, 4 if severity != "minor" else 2))
            collision_type = str(rng.choice(COLLISION_TYPES, p=[0.30, 0.24, 0.18, 0.20, 0.08]))

            rows.append(
                {
                    "accident_id": accident_id,
                    "timestamp": timestamp.isoformat(),
                    "latitude": round(point.y, 7),
                    "longitude": round(point.x, 7),
                    "severity": severity,
                    "road_type": hotspot["road_type"],
                    "collision_type": collision_type,
                    "injury_count": injury_count,
                    "fatality_count": fatality_count,
                    "weather_proxy": "rainy" if rainfall > 15.0 else "clear",
                    "humidity_proxy": round(humidity, 2),
                }
            )
            accident_id += 1

    accidents = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return accidents


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    rng = np.random.default_rng(args.seed)

    date_index = pd.date_range(args.start_date, args.end_date, freq="D")
    boundary = build_boundary()
    weather = generate_weather(date_index, rng)
    holidays = generate_holidays(date_index)
    accidents = generate_accidents(date_index, weather, holidays, boundary, rng)

    boundary_path = ensure_parent_dir(config["data"]["boundary_geojson"])
    weather_path = ensure_parent_dir(config["data"]["weather_csv"])
    holiday_path = ensure_parent_dir(config["data"]["holiday_csv"])
    accidents_path = ensure_parent_dir(config["data"]["accidents_csv"])

    boundary.to_file(boundary_path, driver="GeoJSON")
    weather.to_csv(weather_path, index=False)
    holidays.to_csv(holiday_path, index=False)
    accidents.to_csv(accidents_path, index=False)

    summary = {
        "dates": f"{date_index.min().date()} -> {date_index.max().date()}",
        "num_accidents": len(accidents),
        "num_weather_rows": len(weather),
        "holiday_count": len(holidays),
    }
    print(summary)


if __name__ == "__main__":
    main()
