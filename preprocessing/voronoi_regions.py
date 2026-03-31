from __future__ import annotations

import geopandas as gpd
from shapely.geometry import MultiPoint
from shapely.ops import unary_union, voronoi_diagram

def build_voronoi_cells(
    intersections: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    if intersections.empty:
        raise ValueError("Intersection GeoDataFrame is empty.")

    boundary = boundary.to_crs(intersections.crs)
    boundary_geom = unary_union(boundary.geometry)
    seeds = intersections.geometry.tolist()
    diagram = voronoi_diagram(MultiPoint(seeds), envelope=boundary_geom.envelope, edges=False)

    polygons = []
    for polygon in diagram.geoms:
        clipped = polygon.intersection(boundary_geom)
        if not clipped.is_empty and clipped.area > 0:
            polygons.append(clipped)

    cells = gpd.GeoDataFrame(
        {"cell_id": range(len(polygons))},
        geometry=polygons,
        crs=intersections.crs,
    )

    representatives = gpd.GeoDataFrame(
        cells[["cell_id"]].copy(),
        geometry=cells.geometry.representative_point(),
        crs=cells.crs,
    )
    assignment = gpd.sjoin_nearest(
        representatives,
        intersections[["node_id", "geometry"]],
        how="left",
    ).drop(columns="index_right")
    cells = cells.merge(assignment[["cell_id", "node_id"]], on="cell_id", how="left")

    dissolved = cells.dissolve(by="node_id", as_index=False)
    dissolved["cell_area_m2"] = dissolved.geometry.area
    return dissolved.reset_index(drop=True)


def assign_accidents_to_cells(
    accidents: gpd.GeoDataFrame,
    cells: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    accidents = accidents.to_crs(cells.crs)
    joined = gpd.sjoin(
        accidents,
        cells[["node_id", "geometry"]],
        how="left",
        predicate="within",
    ).drop(columns="index_right")

    missing_mask = joined["node_id"].isna()
    joined["distance_to_cell_m"] = 0.0
    if missing_mask.any():
        nearest = gpd.sjoin_nearest(
            joined.loc[missing_mask, accidents.columns],
            cells[["node_id", "geometry"]],
            how="left",
            distance_col="distance_to_cell_m",
        ).drop(columns="index_right")
        joined.loc[missing_mask, "node_id"] = nearest["node_id"].to_numpy()
        joined.loc[missing_mask, "distance_to_cell_m"] = nearest["distance_to_cell_m"].to_numpy()

    joined["node_id"] = joined["node_id"].astype(int)
    return joined
