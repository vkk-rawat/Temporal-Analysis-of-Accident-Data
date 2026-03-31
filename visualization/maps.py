from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_prediction_map(
    cells_geojson: str | Path,
    predictions_csv: str | Path,
    join_column: str = "node_id",
) -> gpd.GeoDataFrame:
    cells = gpd.read_file(cells_geojson)
    predictions = pd.read_csv(predictions_csv)
    return cells.merge(predictions, on=join_column, how="left")


def plot_hotspots(
    cells: gpd.GeoDataFrame,
    value_column: str = "risk_probability",
    title: str = "Predicted Crash Risk by Voronoi Region",
    output_path: str | Path | None = None,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 10))
    cells.plot(
        column=value_column,
        cmap="Reds",
        linewidth=0.2,
        edgecolor="black",
        legend=True,
        ax=axis,
    )
    axis.set_title(title)
    axis.set_axis_off()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_spatial_graph(
    intersections_geojson: str | Path,
    adjacency: np.ndarray,
    output_path: str | Path | None = None,
) -> None:
    intersections = gpd.read_file(intersections_geojson)
    coords = intersections.geometry
    x_coords = coords.x.to_numpy()
    y_coords = coords.y.to_numpy()

    figure, axis = plt.subplots(figsize=(10, 10))
    for source in range(adjacency.shape[0]):
        for target in range(source + 1, adjacency.shape[1]):
            if adjacency[source, target] <= 0.0:
                continue
            axis.plot(
                [x_coords[source], x_coords[target]],
                [y_coords[source], y_coords[target]],
                color="steelblue",
                linewidth=max(adjacency[source, target] * 500.0, 0.3),
                alpha=0.4,
            )

    axis.scatter(x_coords, y_coords, s=8, color="darkred")
    axis.set_title("Voronoi Intersection Graph")
    axis.set_axis_off()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def export_qgis_join_layer(
    cells_geojson: str | Path,
    predictions_csv: str | Path,
    output_geojson: str | Path,
) -> None:
    joined = load_prediction_map(cells_geojson, predictions_csv)
    Path(output_geojson).parent.mkdir(parents=True, exist_ok=True)
    joined.to_file(output_geojson, driver="GeoJSON")
