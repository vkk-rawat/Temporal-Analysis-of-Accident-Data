from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from evaluation.metrics import binary_classification_metrics, optimize_threshold
from models.vstgcn import VSTGCN
from preprocessing.utils import ensure_parent_dir, load_config, persist_json
from training.dataset import ArrayStandardizer, SpatioTemporalCrashDataset, load_npz_bundle, temporal_split_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the hybrid VSTGCN crash-risk model.")
    parser.add_argument("--config", default="configs/kolkata_experiment.yaml", help="Path to experiment config.")
    return parser.parse_args()


def compute_positive_class_weight(labels: np.ndarray) -> float:
    positives = float(labels.sum())
    negatives = float(labels.size - positives)
    if positives == 0.0:
        return 1.0
    return negatives / positives


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    static_inputs: torch.Tensor,
    adjacency: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities = []
    targets = []

    with torch.no_grad():
        for batch in loader:
            dynamic = batch["dynamic"].to(device)
            external = batch["external"].to(device)
            label = batch["label"].to(device)

            logits = model(dynamic, static_inputs, adjacency, external)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            targets.append(label.cpu().numpy())

    return np.concatenate(probabilities, axis=0), np.concatenate(targets, axis=0)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    bundle = load_npz_bundle(config["data"]["processed_npz"])

    sequence_length = int(config["project"]["sequence_length"])
    prediction_horizon = int(config["project"]["prediction_horizon"])
    split_ratios = config["training"]["temporal_split"]
    train_indices, val_indices, test_indices = temporal_split_indices(
        num_steps=bundle["dynamic"].shape[0],
        sequence_length=sequence_length,
        split_ratios=split_ratios,
        gap=prediction_horizon,
    )

    dynamic_scaler = ArrayStandardizer.fit(bundle["dynamic"][: train_indices.max() + 1])
    external_scaler = ArrayStandardizer.fit(bundle["external"][: train_indices.max() + 1])
    static_scaler = ArrayStandardizer.fit(bundle["static"])

    dynamic = dynamic_scaler.transform(bundle["dynamic"])
    external = external_scaler.transform(bundle["external"])
    static = static_scaler.transform(bundle["static"])
    labels = bundle["labels"].astype(np.float32)

    train_dataset = SpatioTemporalCrashDataset(dynamic, external, labels, sequence_length, train_indices)
    val_dataset = SpatioTemporalCrashDataset(dynamic, external, labels, sequence_length, val_indices)
    test_dataset = SpatioTemporalCrashDataset(dynamic, external, labels, sequence_length, test_indices)

    batch_size = int(config["training"]["batch_size"])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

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

    class_weight_config = config["training"]["positive_class_weight"]
    pos_weight = (
        compute_positive_class_weight(labels[train_indices])
        if class_weight_config == "auto"
        else float(class_weight_config)
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )

    checkpoint_path = ensure_parent_dir(config["training"]["checkpoint_path"])
    metrics_path = Path(config.get("outputs", {}).get("metrics_json", "outputs/training_metrics.json"))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0
    best_threshold = 0.5
    history: list[dict[str, float]] = []

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            dynamic_batch = batch["dynamic"].to(device)
            external_batch = batch["external"].to(device)
            label_batch = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(dynamic_batch, static_tensor, adjacency_tensor, external_batch)
            loss = criterion(logits, label_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * dynamic_batch.size(0)

        val_probabilities, val_targets = evaluate_model(model, val_loader, static_tensor, adjacency_tensor, device)
        tuned_threshold, val_metrics = optimize_threshold(val_probabilities, val_targets)
        epoch_metrics = {
            "epoch": float(epoch),
            "train_loss": running_loss / len(train_dataset),
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_auc": val_metrics["auc"],
            "val_threshold": tuned_threshold,
        }
        history.append(epoch_metrics)

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_threshold = tuned_threshold
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "threshold": best_threshold,
                    "dynamic_mean": dynamic_scaler.mean,
                    "dynamic_std": dynamic_scaler.std,
                    "external_mean": external_scaler.mean,
                    "external_std": external_scaler.std,
                    "static_mean": static_scaler.mean,
                    "static_std": static_scaler.std,
                    "config": config,
                    "history": history,
                },
                checkpoint_path,
            )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_probabilities, test_targets = evaluate_model(model, test_loader, static_tensor, adjacency_tensor, device)
    test_metrics = binary_classification_metrics(test_probabilities, test_targets, threshold=float(checkpoint["threshold"]))

    persist_json(
        {
            "best_validation_f1": best_val_f1,
            "best_threshold": best_threshold,
            "test_metrics": test_metrics,
            "training_history": history,
        },
        metrics_path,
    )


if __name__ == "__main__":
    main()
