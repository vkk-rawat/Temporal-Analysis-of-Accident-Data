from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from models.vstgcn import VSTGCN
from preprocessing.utils import ensure_parent_dir, load_config
from training.dataset import ArrayStandardizer, SpatioTemporalCrashDataset, load_npz_bundle, temporal_split_indices
from training.train import evaluate_model
from visualization.maps import export_qgis_join_layer, plot_hotspots, plot_spatial_graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export node-level crash-risk predictions for the smoke test.")
    parser.add_argument("--config", default="configs/kolkata_smoke_test.yaml", help="Path to experiment config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    bundle = load_npz_bundle(config["data"]["processed_npz"])
    checkpoint = torch.load(config["training"]["checkpoint_path"], map_location="cpu", weights_only=False)

    sequence_length = int(config["project"]["sequence_length"])
    prediction_horizon = int(config["project"]["prediction_horizon"])
    _, _, test_indices = temporal_split_indices(
        num_steps=bundle["dynamic"].shape[0],
        sequence_length=sequence_length,
        split_ratios=config["training"]["temporal_split"],
        gap=prediction_horizon,
    )

    dynamic_scaler = ArrayStandardizer(checkpoint["dynamic_mean"], checkpoint["dynamic_std"])
    external_scaler = ArrayStandardizer(checkpoint["external_mean"], checkpoint["external_std"])
    static_scaler = ArrayStandardizer(checkpoint["static_mean"], checkpoint["static_std"])

    dynamic = dynamic_scaler.transform(bundle["dynamic"])
    external = external_scaler.transform(bundle["external"])
    static = static_scaler.transform(bundle["static"])
    labels = bundle["labels"]

    dataset = SpatioTemporalCrashDataset(dynamic, external, labels, sequence_length, test_indices)
    loader = DataLoader(dataset, batch_size=int(config["training"]["batch_size"]), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    static_tensor = torch.from_numpy(static).to(device)
    adjacency_tensor = torch.from_numpy(bundle["adjacency"].astype(np.float32)).to(device)

    model = VSTGCN(
        dynamic_input_dim=dynamic.shape[-1],
        static_input_dim=static.shape[-1],
        external_input_dim=external.shape[-1],
        hidden_dim=int(config["model"]["gcn_hidden_dim"]),
        gcn_layers=int(config["model"]["gcn_layers"]),
        transformer_heads=int(config["model"]["transformer_heads"]),
        transformer_layers=int(config["model"]["transformer_layers"]),
        dropout=float(config["model"]["transformer_dropout"]),
        external_hidden_dim=int(config["model"]["external_hidden_dim"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    probabilities, targets = evaluate_model(model, loader, static_tensor, adjacency_tensor, device)
    node_ids = bundle["node_ids"].astype(int)
    timestamps = bundle["timestamps"]

    records = []
    for sample_index, end_index in enumerate(test_indices):
        timestamp = timestamps[end_index]
        for node_position, node_id in enumerate(node_ids):
            records.append(
                {
                    "timestamp": timestamp,
                    "node_id": int(node_id),
                    "risk_probability": float(probabilities[sample_index, node_position]),
                    "true_label": int(targets[sample_index, node_position]),
                }
            )

    predictions = pd.DataFrame(records)
    latest_timestamp = predictions["timestamp"].max()
    latest = (
        predictions[predictions["timestamp"] == latest_timestamp][["node_id", "risk_probability", "true_label"]]
        .rename(
            columns={
                "risk_probability": "latest_risk_probability",
                "true_label": "latest_true_label",
            }
        )
        .reset_index(drop=True)
    )

    summary = (
        predictions.groupby("node_id", as_index=False)
        .agg(
            mean_test_probability=("risk_probability", "mean"),
            test_positive_rate=("true_label", "mean"),
        )
        .merge(latest, on="node_id", how="left")
    )

    predictions_csv = ensure_parent_dir(config["outputs"]["predictions_csv"])
    summary.to_csv(predictions_csv, index=False)

    prediction_geojson = ensure_parent_dir(config["outputs"]["prediction_geojson"])
    export_qgis_join_layer(
        cells_geojson=config["data"]["cells_geojson"],
        predictions_csv=predictions_csv,
        output_geojson=prediction_geojson,
    )

    plot_hotspots(
        cells=gpd.read_file(prediction_geojson),
        value_column="latest_risk_probability",
        title=f"Predicted Crash Risk ({latest_timestamp})",
        output_path=config["outputs"]["hotspot_png"],
    )
    plot_spatial_graph(
        intersections_geojson=config["data"]["intersections_geojson"],
        adjacency=bundle["adjacency"],
        output_path=config["outputs"]["graph_png"],
    )

    print(
        {
            "latest_timestamp": latest_timestamp,
            "num_prediction_rows": len(summary),
            "predictions_csv": str(predictions_csv),
            "prediction_geojson": str(prediction_geojson),
        }
    )


if __name__ == "__main__":
    main()
