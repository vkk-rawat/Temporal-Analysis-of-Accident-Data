from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np

from preprocessing.accident_ingest import load_accident_records
from preprocessing.feature_engineering import (
    aggregate_accidents_to_time_buckets,
    build_static_node_features,
    load_weather_timeseries,
    merge_external_features,
    prepare_model_arrays,
)
from preprocessing.road_network import (
    build_connectivity_matrix,
    download_road_network,
    extract_intersections,
    graph_to_projected_gdfs,
    load_boundary,
)
from preprocessing.utils import ensure_parent_dir, load_config, persist_json
from preprocessing.voronoi_regions import assign_accidents_to_cells, build_voronoi_cells


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Kolkata spatio-temporal accident dataset.")
    parser.add_argument("--config", default="configs/kolkata_experiment.yaml", help="Path to experiment config.")
    return parser.parse_args()


def resolve_boundary(config: dict) -> gpd.GeoDataFrame:
    target_crs = config["project"]["projected_crs"]
    boundary_path = Path(config["data"]["boundary_geojson"])
    if boundary_path.exists():
        return gpd.read_file(boundary_path).to_crs(target_crs)
    return load_boundary(config["project"]["city"], target_crs)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    target_crs = config["project"]["projected_crs"]

    accidents = load_accident_records(
        config["data"]["accidents_csv"],
        target_crs=target_crs,
    )
    boundary = resolve_boundary(config)

    road_graph = download_road_network(
        place_name=config["project"]["city"],
        boundary=boundary,
        network_type=config["osm"]["network_type"],
    )
    road_graph, nodes, _ = graph_to_projected_gdfs(road_graph, target_crs)
    intersections = extract_intersections(
        road_graph,
        nodes,
        min_degree=config["osm"]["min_intersection_degree"],
    )

    cells = build_voronoi_cells(intersections, boundary)
    accidents = assign_accidents_to_cells(accidents, cells)

    static_nodes, _ = build_static_node_features(intersections, road_graph)
    static_nodes = static_nodes[static_nodes["node_id"].isin(cells["node_id"])].copy()
    static_nodes = static_nodes.sort_values("node_id").reset_index(drop=True)
    cells = cells[cells["node_id"].isin(static_nodes["node_id"])].sort_values("node_id").reset_index(drop=True)
    intersections = intersections[intersections["node_id"].isin(static_nodes["node_id"])].sort_values("node_id").reset_index(drop=True)

    panel = aggregate_accidents_to_time_buckets(
        accidents,
        node_ids=static_nodes["node_id"].tolist(),
        time_window=config["project"]["time_window"],
    )
    weather = load_weather_timeseries(
        config["data"]["weather_csv"],
        time_window=config["project"]["time_window"],
    )
    panel, external = merge_external_features(panel, weather, config["data"]["holiday_csv"])
    adjacency = build_connectivity_matrix(road_graph, static_nodes["node_id"].tolist())
    bundle = prepare_model_arrays(
        panel=panel,
        static_nodes=static_nodes,
        adjacency=adjacency,
        prediction_horizon=config["project"]["prediction_horizon"],
    )

    npz_path = ensure_parent_dir(config["data"]["processed_npz"])
    np.savez_compressed(npz_path, **bundle)

    ensure_parent_dir(config["data"]["cells_geojson"])
    ensure_parent_dir(config["data"]["intersections_geojson"])
    ensure_parent_dir(config["data"]["assigned_accidents_geojson"])
    cells.to_file(config["data"]["cells_geojson"], driver="GeoJSON")
    intersections.to_file(config["data"]["intersections_geojson"], driver="GeoJSON")
    accidents.to_file(config["data"]["assigned_accidents_geojson"], driver="GeoJSON")

    persist_json(
        {
            "city": config["project"]["city"],
            "projected_crs": target_crs,
            "time_window": config["project"]["time_window"],
            "sequence_length": config["project"]["sequence_length"],
            "prediction_horizon": config["project"]["prediction_horizon"],
            "num_nodes": int(bundle["adjacency"].shape[0]),
            "num_time_steps": int(bundle["dynamic"].shape[0]),
            "dynamic_features": bundle["dynamic_feature_names"].tolist(),
            "external_features": bundle["external_feature_names"].tolist(),
            "static_features": bundle["static_feature_names"].tolist(),
            "weather_feature_summary": external.describe(include="all").fillna(0).to_dict(),
        },
        config["data"]["metadata_json"],
    )


if __name__ == "__main__":
    main()
