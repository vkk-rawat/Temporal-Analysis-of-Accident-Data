from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score


def binary_classification_metrics(
    probabilities: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    probabilities = np.asarray(probabilities).reshape(-1)
    targets = np.asarray(targets).reshape(-1).astype(int)
    predictions = (probabilities >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        targets,
        predictions,
        average="binary",
        zero_division=0,
    )
    auc = float("nan")
    if len(np.unique(targets)) > 1:
        auc = roc_auc_score(targets, probabilities)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": float(auc),
        "threshold": float(threshold),
    }


def optimize_threshold(
    probabilities: np.ndarray,
    targets: np.ndarray,
    candidate_thresholds: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    if candidate_thresholds is None:
        candidate_thresholds = np.linspace(0.10, 0.90, 17)

    best_threshold = 0.5
    best_metrics = binary_classification_metrics(probabilities, targets, threshold=best_threshold)

    for threshold in candidate_thresholds:
        metrics = binary_classification_metrics(probabilities, targets, threshold=float(threshold))
        if metrics["f1"] > best_metrics["f1"]:
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics

