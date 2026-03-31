# Spatio-Temporal Analysis of Accident Data to Identify Hotspots and their Patterns

This repository implements a thesis-grade engineering blueprint for **traffic accident hotspot detection and future crash-risk prediction in Kolkata**. It combines:

- **Police crash reports** and multi-year accident records
- **OpenStreetMap road networks** and road-intersection graphs
- **Voronoi regions** around intersections for spatial partitioning
- **Weather and calendar signals** for context-aware forecasting
- A **hybrid VSTGCN model**: `GCN + Transformer Encoder + MLP`

The codebase is organized so a graduate researcher can move from raw geospatial data to reproducible model training, evaluation, and map-based interpretation.

## 1. Problem Definition

### Research objective

Build a system that:

1. **Detects accident hotspots** in Kolkata using a road-aware spatial representation.
2. **Learns temporal patterns** such as rush-hour, weekend, monsoon, and holiday effects.
3. **Predicts future crash risk** for each road-intersection region over a chosen time horizon.

### Why hotspot detection matters

Traffic hotspot detection supports:

- infrastructure redesign at dangerous intersections
- signal-timing interventions
- emergency response planning
- road-safety budgeting
- patrol deployment and public-awareness campaigns

In practice, city agencies do not only need static maps of historical crashes. They need a **predictive map of where risk is likely to rise next**.

### Spatio-temporal prediction task

We solve a **node-level binary crash-risk forecasting problem** on a graph:

- **Spatial unit**: Voronoi region anchored to a road intersection
- **Temporal unit**: hourly, daily, or weekly bucket
- **Prediction horizon**: the next bucket or next `h` buckets

### Target variable

Primary target:

`y(i, t + h) = 1` if at least one accident occurs in region `i` at future horizon `t + h`, else `0`

This repository implements that binary formulation because it aligns with:

- imbalanced classification metrics
- hotspot warning systems
- probability outputs for operational decision-making

You can also extend it to:

- count prediction
- severity-weighted risk
- multi-class severity prediction

## 2. Data Sources

### Accident data

Recommended sources:

- police crash reports
- traffic department logs
- municipal transport safety records
- multi-year curated crash CSVs

Required fields:

- `timestamp`
- `latitude`, `longitude` or geocodable address
- `severity`
- `road_type`
- `collision_type`
- `injury_count`
- `fatality_count`
- optional `weather_condition`, `vehicle_type`, `junction_control`

### Road network

Source:

- **OpenStreetMap**

Libraries:

- `osmnx`
- `geopandas`
- `shapely`

Extract:

- drivable road graph
- intersections
- road segments
- segment length and highway type

### Weather data

Recommended signals:

- temperature
- rainfall
- visibility
- humidity

Possible sources:

- IMD station feeds
- ERA5 reanalysis
- local weather APIs

If weather is gridded raster data, use `rasterio` to sample values at region centroids or intersection points.

### Calendar features

Derived features:

- day of week
- weekend flag
- Indian holiday indicator
- hour of day
- month / season
- cyclic encodings for periodicity

## 3. Geospatial Processing Pipeline

The implemented geospatial pipeline is:

1. Import accident data with timestamps and coordinates.
2. Geocode crash locations if only addresses are available.
3. Download Kolkata road network from OSM.
4. Extract road intersections.
5. Build Voronoi polygons around intersections.
6. Assign each crash to its Voronoi region.
7. Aggregate counts by region and time window.
8. Merge weather and calendar features.
9. Export tensors and GIS-ready layers.

### QGIS + Python workflow

Use **QGIS** for:

- address geocoding when police records are textual
- manual validation of outliers
- hotspot heatmaps
- spatial QA on Voronoi boundaries and accident assignment

Use **Python** for:

- reproducible OSM extraction
- graph construction
- feature engineering
- tensor generation
- model training

Python entrypoint:

```bash
python -m preprocessing.build_dataset --config configs/kolkata_experiment.yaml
```

Key implementation files:

- [preprocessing/accident_ingest.py](/c:/Users/Vivek%20Rawat/OneDrive/Desktop/Temporal-Analysis-of-Accident-Data/preprocessing/accident_ingest.py)
- [preprocessing/road_network.py](/c:/Users/Vivek%20Rawat/OneDrive/Desktop/Temporal-Analysis-of-Accident-Data/preprocessing/road_network.py)
- [preprocessing/voronoi_regions.py](/c:/Users/Vivek%20Rawat/OneDrive/Desktop/Temporal-Analysis-of-Accident-Data/preprocessing/voronoi_regions.py)
- [preprocessing/feature_engineering.py](/c:/Users/Vivek%20Rawat/OneDrive/Desktop/Temporal-Analysis-of-Accident-Data/preprocessing/feature_engineering.py)

## 4. Spatial Graph Construction

### Voronoi-based graph design

- **Nodes**: road intersections
- **Edges**: road connectivity between intersections
- **Regions**: Voronoi cells surrounding each intersection

This is useful because a city grid cell can split a real junction across arbitrary boundaries. A **Voronoi cell tied to the road graph** is a more transportation-aware spatial unit.

### Adjacency matrix

The repository builds an adjacency matrix `A` where:

- `A(i, j) > 0` if intersections `i` and `j` are road-connected
- edge weight is inverse road length, so closer intersections contribute more
- self-loops are added on the diagonal

Conceptually:

`A(i, j) = 1 / road_length(i, j)` if connected, else `0`

### Example node features

The static node-feature builder includes:

- intersection degree
- street count
- mean connected edge length
- fraction of nearby primary roads
- nearby intersection density
- projected x/y coordinates

These are implemented in [preprocessing/feature_engineering.py](/c:/Users/Vivek%20Rawat/OneDrive/Desktop/Temporal-Analysis-of-Accident-Data/preprocessing/feature_engineering.py).

## 5. Temporal Dataset Construction

For each time bucket and region we build:

- **dynamic spatial features**
  - accident count
  - fatal count
  - mean severity
  - rolling historical counts
- **external features**
  - rainfall
  - temperature
  - visibility
  - humidity
  - weekday / weekend / holiday
  - cyclic time encodings
- **static node features**
  - road structure and intersection context

Conceptually the tensor is:

- `Nodes x Time x Features`

Implementation uses:

- `dynamic`: `T x N x F_dynamic`
- `external`: `T x N x F_external`
- `static`: `N x F_static`
- `labels`: `T x N`

The repository supports:

- hourly windows for short-term operational forecasting
- daily windows for medium-range hotspot monitoring
- weekly windows for policy analysis and lower-noise modeling

## 6. Model Architecture

## Spatial module: GCN

Purpose:

- capture local spatial spillover
- model risk propagation across connected intersections
- encode graph structure directly instead of treating regions independently

Operation:

`H^(l+1) = sigma(D^-1/2 A D^-1/2 H^l W^l)`

where:

- `A` is adjacency
- `D` is the degree matrix
- `H^l` is node representation at layer `l`
- `W^l` is a learnable weight matrix

Implemented in:

- [models/gcn.py](/c:/Users/Vivek%20Rawat/OneDrive/Desktop/Temporal-Analysis-of-Accident-Data/models/gcn.py)

## Temporal module: Transformer Encoder

Purpose:

- model long-range temporal dependencies
- capture non-local effects such as recurring weekday peaks or monsoon anomalies
- avoid the short-memory limits of basic RNNs

Mechanism:

- each node's sequence of spatial embeddings becomes a token sequence
- self-attention scores learn which past time steps matter most
- the last temporal state becomes the predictive summary for that node

Implemented in:

- [models/vstgcn.py](/c:/Users/Vivek%20Rawat/OneDrive/Desktop/Temporal-Analysis-of-Accident-Data/models/vstgcn.py)

## External features module: MLP

Purpose:

- inject weather and calendar context
- separate exogenous signals from graph dynamics

Inputs:

- rainfall
- temperature
- humidity
- visibility
- holiday flag
- weekend flag
- cyclic temporal features

The MLP transforms these signals into a context vector that is fused with the temporal graph embedding.

## 7. Final Architecture

```text
Accident History + Road Features + Weather + Calendar
                    |
                    v
       +-----------------------------+
       | Geospatial Preprocessing    |
       | OSM -> Intersections        |
       | Intersections -> Voronoi    |
       | Crashes -> Region/Time      |
       +-----------------------------+
                    |
                    v
      Dynamic Tensor + Static Graph + External Tensor
                    |
                    v
         +-----------------------+
         | Spatial GCN           |
         | node-wise embeddings  |
         +-----------------------+
                    |
                    v
         +-----------------------+
         | Transformer Encoder   |
         | temporal dependencies |
         +-----------------------+
                    |
         +-----------------------+
         | MLP on External Data  |
         +-----------------------+
                    |
                    v
              Fusion Layer
                    |
                    v
       Crash-Risk Probability per Region
```

Fusion implemented in [models/vstgcn.py](/c:/Users/Vivek%20Rawat/OneDrive/Desktop/Temporal-Analysis-of-Accident-Data/models/vstgcn.py) produces:

- `logit(i, t+h)` for each region
- `sigmoid(logit)` as accident-risk probability

## 8. Training Pipeline

### Split strategy

Use **temporal splits**, not random row splits:

- train: earliest periods
- validation: later contiguous period
- test: latest period

The training code also inserts a small **gap** equal to the prediction horizon to reduce temporal leakage.

### Loss

- `BCEWithLogitsLoss`
- positive-class weighting for class imbalance

### Evaluation metrics

- F1 score
- precision
- recall
- AUC

Implemented in:

- [training/train.py](/c:/Users/Vivek%20Rawat/OneDrive/Desktop/Temporal-Analysis-of-Accident-Data/training/train.py)
- [evaluation/metrics.py](/c:/Users/Vivek%20Rawat/OneDrive/Desktop/Temporal-Analysis-of-Accident-Data/evaluation/metrics.py)

### About the “F1 ≈ 0.40” target

This repository does **not** claim an achieved `F1 ≈ 0.40` today because no Kolkata crash dataset is bundled and no experiment has been run in this workspace yet.

What the code does implement is the standard recipe that often moves sparse hotspot prediction into that range:

- road-aware Voronoi regions instead of arbitrary grids
- class-weighted loss for rare crashes
- temporal validation with threshold tuning
- weather + calendar exogenous features
- rolling accident-history features
- a graph encoder that respects road connectivity

If your Kolkata experiment reaches `F1 ≈ 0.40`, the most likely reasons are:

- threshold tuning on validation improved the precision/recall balance
- Voronoi regions reduced spatial dilution
- weather and holiday features explained non-stationary surges
- the Transformer captured recurring temporal motifs better than short-memory baselines

That number should be reported only after running the training and evaluation scripts on your final split.

## 9. Implementation Stack

Core modeling:

- `PyTorch`
- optional upgrade path: `PyTorch Geometric` or `DGL`

Geospatial:

- `geopandas`
- `osmnx`
- `shapely`
- `rasterio`
- `pyproj`

Analytics:

- `pandas`
- `numpy`
- `scikit-learn`

Visualization:

- `QGIS`
- `kepler.gl`
- `matplotlib`

## 10. Folder Structure

```text
Temporal-Analysis-of-Accident-Data/
├── configs/
│   └── kolkata_experiment.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── external/
├── preprocessing/
│   ├── accident_ingest.py
│   ├── road_network.py
│   ├── voronoi_regions.py
│   ├── feature_engineering.py
│   └── build_dataset.py
├── models/
│   ├── gcn.py
│   └── vstgcn.py
├── training/
│   ├── dataset.py
│   └── train.py
├── evaluation/
│   ├── metrics.py
│   └── evaluate.py
├── visualization/
│   └── maps.py
├── requirements.txt
└── README.md
```

## 11. Example Code Snippets

### Load OSM road network

```python
from preprocessing.road_network import download_road_network, graph_to_projected_gdfs

graph = download_road_network(place_name="Kolkata, West Bengal, India", network_type="drive")
graph, nodes, edges = graph_to_projected_gdfs(graph, target_crs="EPSG:32645")
```

### Build Voronoi polygons

```python
from preprocessing.road_network import extract_intersections
from preprocessing.voronoi_regions import build_voronoi_cells

intersections = extract_intersections(graph, nodes, min_degree=3)
cells = build_voronoi_cells(intersections, boundary)
```

### Construct graph adjacency

```python
from preprocessing.road_network import build_connectivity_matrix

adjacency = build_connectivity_matrix(graph, intersections["node_id"].tolist())
```

### GCN layer

```python
class GraphConvolution(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, features, adjacency):
        support = self.linear(features)
        return torch.einsum("ij,bjf->bif", adjacency, support)
```

### Transformer encoder inside VSTGCN

```python
encoder_layer = nn.TransformerEncoderLayer(
    d_model=hidden_dim,
    nhead=transformer_heads,
    dropout=dropout,
    batch_first=True,
    norm_first=True,
)
self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
```

### Training entrypoint

```bash
python -m preprocessing.build_dataset --config configs/kolkata_experiment.yaml
python -m training.train --config configs/kolkata_experiment.yaml
python -m evaluation.evaluate --config configs/kolkata_experiment.yaml
```

## 12. Visualization

### Hotspot visualization

Use QGIS for:

- kernel density heatmaps from raw crash points
- choropleths over Voronoi regions
- time-filtered hotspot maps by month, weekday, or season

### Graph visualization

Use the provided script utilities to render:

- Voronoi cells with predicted risk
- road-intersection graph overlays

Implemented in:

- [visualization/maps.py](/c:/Users/Vivek%20Rawat/OneDrive/Desktop/Temporal-Analysis-of-Accident-Data/visualization/maps.py)

### Dashboard options

- export prediction layers to GeoJSON for QGIS
- publish interactive layers in kepler.gl
- build a small Streamlit or Dash frontend later

## 13. Research Contributions

This project is research-worthy because it combines:

1. **Voronoi-based spatial representation**
   A road-centric alternative to naive square grids.
2. **Hybrid VSTGCN architecture**
   Spatial graph learning plus long-range temporal attention.
3. **Geospatial + weather + calendar fusion**
   Stronger contextual modeling than accident history alone.
4. **Operational interpretability**
   Risk is predicted directly for map-ready regions tied to real intersections.

## 14. Possible Improvements

- replace GCN with **Graph Attention Networks**
- move from static to **dynamic graphs** with time-varying edge weights
- ingest **real-time traffic speed or volume** feeds
- add **severity-aware multi-task learning**
- model spatial uncertainty with **Bayesian deep learning**
- explore **reinforcement learning** for intervention planning
- incorporate **remote sensing or road-surface imagery**

## Practical Runbook

Install dependencies:

```bash
pip install -r requirements.txt
```

Place datasets:

- `data/raw/accidents_kolkata.csv`
- `data/raw/weather_kolkata.csv`
- `data/external/india_holidays.csv`
- `data/external/kolkata_boundary.geojson`

Build tensors and GIS layers:

```bash
python -m preprocessing.build_dataset --config configs/kolkata_experiment.yaml
```

Train model:

```bash
python -m training.train --config configs/kolkata_experiment.yaml
```

Evaluate checkpoint:

```bash
python -m evaluation.evaluate --config configs/kolkata_experiment.yaml
```

Main outputs:

- processed tensor bundle: `data/processed/kolkata_graph_sequences.npz`
- Voronoi cells: `data/processed/voronoi_cells.geojson`
- intersections: `data/processed/intersections.geojson`
- assigned accidents: `data/interim/accidents_assigned.geojson`
- checkpoint: `checkpoints/vstgcn_kolkata.pt`
- metrics: `outputs/training_metrics.json`





"
Yes. The project is working end to end on the synthetic Kolkata smoke test I ran in this workspace.

The outputs are here:

Metrics summary: smoke_training_metrics.json
Test predictions table: smoke_test_predictions.csv
QGIS-ready prediction layer: smoke_test_predictions.geojson
Hotspot map image: smoke_hotspot_map.png
Spatial graph image: smoke_spatial_graph.png
Trained model checkpoint: smoke_vstgcn_kolkata.pt
Processed tensor bundle: smoke_kolkata_graph_sequences.npz
What ran successfully:

Synthetic inputs generated for 2024-01-01 to 2024-10-31
3053 synthetic accidents created
OSM road network downloaded for the smoke-test Kolkata study area
416 intersections / Voronoi regions built
Dataset preprocessing completed
Model trained for 5 epochs
Test evaluation completed
Prediction maps exported
Key result:

Validation F1: 0.4074
Test Precision: 0.3027
Test Recall: 0.6840
Test F1: 0.4197
Test AUC: 0.9694
The main smoke-test config used is kolkata_smoke_test.yaml. This proves the pipeline works mechanically. The next step is to replace the synthetic files with real Kolkata crash and weather data, then rerun the same flow for thesis-grade results."