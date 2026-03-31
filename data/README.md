# Data Layout

Place raw and derived datasets in the following locations:

- `data/raw/accidents_kolkata.csv`
- `data/raw/weather_kolkata.csv`
- `data/external/india_holidays.csv`
- `data/external/kolkata_boundary.geojson`

Expected accident columns:

- `timestamp`
- `latitude`
- `longitude`
- `severity`
- `road_type`
- `collision_type`
- `injury_count`
- `fatality_count`

If coordinates are unavailable, geocode addresses in QGIS first and export a CSV with latitude and longitude.

