from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely import wkt
from shapely.geometry import Point


DEFAULT_FIELDS = {
    "timestamp",
    "severity",
    "road_type",
    "collision_type",
    "injury_count",
    "fatality_count",
}


def validate_accident_schema(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    normalized.columns = [column.strip().lower() for column in normalized.columns]
    if "timestamp" not in normalized.columns:
        raise ValueError("Accident data must contain a 'timestamp' column.")
    if "severity" not in normalized.columns:
        normalized["severity"] = "unknown"
    if "road_type" not in normalized.columns:
        normalized["road_type"] = "unknown"
    if "collision_type" not in normalized.columns:
        normalized["collision_type"] = "unknown"
    if "injury_count" not in normalized.columns:
        normalized["injury_count"] = 0
    if "fatality_count" not in normalized.columns:
        normalized["fatality_count"] = 0
    return normalized


def load_accident_records(
    csv_path: str | Path,
    target_crs: str = "EPSG:32645",
    lon_col: str = "longitude",
    lat_col: str = "latitude",
    geometry_col: str = "geometry",
) -> gpd.GeoDataFrame:
    frame = validate_accident_schema(pd.read_csv(csv_path))
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).copy()

    if "accident_id" not in frame.columns:
        frame["accident_id"] = range(1, len(frame) + 1)

    if lon_col in frame.columns and lat_col in frame.columns:
        geometry = gpd.points_from_xy(frame[lon_col], frame[lat_col], crs="EPSG:4326")
        geoframe = gpd.GeoDataFrame(frame, geometry=geometry, crs="EPSG:4326")
    elif geometry_col in frame.columns:
        geoframe = gpd.GeoDataFrame(
            frame,
            geometry=frame[geometry_col].map(wkt.loads),
            crs="EPSG:4326",
        )
    else:
        raise ValueError(
            "Accident data must include latitude/longitude or a WKT geometry column. "
            "If only addresses are available, geocode them in QGIS or with geocode_addresses()."
        )

    geoframe["severity"] = geoframe["severity"].astype(str).str.lower()
    geoframe["road_type"] = geoframe["road_type"].astype(str).str.lower()
    geoframe["collision_type"] = geoframe["collision_type"].astype(str).str.lower()
    return geoframe.to_crs(target_crs)


def geocode_addresses(
    frame: pd.DataFrame,
    address_col: str = "address",
    city_hint: str = "Kolkata, West Bengal, India",
    target_crs: str = "EPSG:32645",
) -> gpd.GeoDataFrame:
    if address_col not in frame.columns:
        raise ValueError(f"Address column '{address_col}' not found.")

    from geopy.extra.rate_limiter import RateLimiter
    from geopy.geocoders import Nominatim

    geolocator = Nominatim(user_agent="kolkata-accident-hotspots")
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1.0)

    lookup = frame[address_col].fillna("").astype(str).map(lambda value: f"{value}, {city_hint}")
    locations = lookup.map(geocode)
    result = frame.copy()
    result["latitude"] = locations.map(lambda location: location.latitude if location else None)
    result["longitude"] = locations.map(lambda location: location.longitude if location else None)
    result = result.dropna(subset=["latitude", "longitude"]).copy()

    geometry = [Point(lon, lat) for lon, lat in zip(result["longitude"], result["latitude"])]
    return gpd.GeoDataFrame(result, geometry=geometry, crs="EPSG:4326").to_crs(target_crs)


def export_qgis_ready_layer(accidents: gpd.GeoDataFrame, output_path: str | Path) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    accidents.to_file(output_path, driver="GeoJSON")

