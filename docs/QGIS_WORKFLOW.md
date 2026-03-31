# QGIS Workflow for Kolkata Accident Hotspot Research

## 1. Import crash records

1. Open QGIS.
2. Add the accident CSV.
3. If latitude and longitude exist, create a point layer from coordinates.
4. If only addresses exist, geocode them with a QGIS geocoding plugin and export the enriched CSV.

## 2. Validate coordinate quality

- inspect points falling outside Kolkata
- fix obvious spelling issues in police report addresses
- flag duplicated crashes with identical timestamp and geometry

## 3. Bring in Voronoi cells and intersections

After running:

```bash
python -m preprocessing.build_dataset --config configs/kolkata_experiment.yaml
```

load:

- `data/processed/voronoi_cells.geojson`
- `data/processed/intersections.geojson`
- `data/interim/accidents_assigned.geojson`

## 4. Create hotspot maps

- Style `voronoi_cells.geojson` by `historical_count` or future `risk_probability` after inference.
- Use Graduated symbology with quantile bins.
- Add transparency so base roads remain visible.

## 5. Add heatmaps from raw accidents

- Use the QGIS heatmap renderer on accident points.
- Compare the point-density heatmap against Voronoi-region aggregates.
- This helps verify that graph regions preserve interpretable hotspot structure.

## 6. Weather rasters

If rainfall or visibility is stored as raster layers:

- load rasters in QGIS for inspection
- use `rasterio` in Python to sample values at intersection points or region centroids
- merge sampled values back into the temporal feature table

## 7. Export research figures

Recommended figures for a thesis:

- Kolkata road network and extracted intersections
- Voronoi tessellation over the road graph
- accident count choropleth by region
- predicted risk choropleth for a selected week
- precision/recall/F1 curves from threshold tuning
