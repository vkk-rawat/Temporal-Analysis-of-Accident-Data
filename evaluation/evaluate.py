from __future__ import annotations

import argparse
import json

import torch
from torch.utils.data import DataLoader

from evaluation.metrics import binary_classification_metrics
from models.vstgcn import VSTGCN
from preprocessing.utils import load_config
from training.dataset import ArrayStandardizer, SpatioTemporalCrashDataset, load_npz_bundle, temporal_split_indices
from training.train import evaluate_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained VSTGCN checkpoint.")
    parser.add_argument("--config", default="configs/kolkata_experiment.yaml", help="Path to experiment config.")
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
    adjacency_tensor = torch.from_numpy(bundle["adjacency"].astype("float32")).to(device)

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
    metrics = binary_classification_metrics(probabilities, targets, threshold=float(checkpoint["threshold"]))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
