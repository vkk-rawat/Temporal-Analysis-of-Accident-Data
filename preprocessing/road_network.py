from __future__ import annotations

from typing import Iterable

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox


def load_boundary(place_name: str, target_crs: str) -> gpd.GeoDataFrame:
    boundary = ox.geocode_to_gdf(place_name)
    return boundary.to_crs(target_crs)


def download_road_network(
    place_name: str | None = None,
    boundary: gpd.GeoDataFrame | None = None,
    network_type: str = "drive",
) -> nx.MultiDiGraph:
    if boundary is not None:
        return ox.graph_from_polygon(boundary.to_crs("EPSG:4326").unary_union, network_type=network_type, simplify=True)
    if place_name is None:
        raise ValueError("Either place_name or boundary must be provided.")
    return ox.graph_from_place(place_name, network_type=network_type, simplify=True)


def graph_to_projected_gdfs(
    graph: nx.MultiDiGraph,
    target_crs: str,
) -> tuple[nx.MultiDiGraph, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    projected_graph = ox.project_graph(graph, to_crs=target_crs)
    nodes, edges = ox.graph_to_gdfs(projected_graph, nodes=True, edges=True)
    return projected_graph, nodes, edges


def extract_intersections(
    graph: nx.MultiDiGraph,
    nodes: gpd.GeoDataFrame,
    min_degree: int = 3,
) -> gpd.GeoDataFrame:
    undirected = graph.to_undirected()
    degree_lookup = dict(undirected.degree())
    selected_nodes = [node_id for node_id, degree in degree_lookup.items() if degree >= min_degree]

    intersections = nodes.loc[nodes.index.intersection(selected_nodes)].copy()
    intersections["node_id"] = intersections.index
    intersections["degree"] = intersections["node_id"].map(degree_lookup).astype(int)

    if "street_count" not in intersections.columns:
        intersections["street_count"] = intersections["degree"]

    return intersections.reset_index(drop=True)


def build_connectivity_matrix(graph: nx.MultiDiGraph, node_ids: Iterable[int]) -> np.ndarray:
    node_ids = list(node_ids)
    index_lookup = {node_id: index for index, node_id in enumerate(node_ids)}
    adjacency = np.zeros((len(node_ids), len(node_ids)), dtype=np.float32)

    for source, target, data in graph.to_undirected().edges(data=True):
        if source not in index_lookup or target not in index_lookup:
            continue
        weight = 1.0 / max(float(data.get("length", 1.0)), 1.0)
        i = index_lookup[source]
        j = index_lookup[target]
        adjacency[i, j] = max(adjacency[i, j], weight)
        adjacency[j, i] = max(adjacency[j, i], weight)

    np.fill_diagonal(adjacency, 1.0)
    return adjacency

