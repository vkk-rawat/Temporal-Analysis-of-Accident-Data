from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class ArrayStandardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "ArrayStandardizer":
        flat = values.reshape(-1, values.shape[-1]).astype(np.float32)
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std[std == 0.0] = 1.0
        return cls(mean=mean, std=std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.std).astype(np.float32)


class SpatioTemporalCrashDataset(Dataset):
    def __init__(
        self,
        dynamic: np.ndarray,
        external: np.ndarray,
        labels: np.ndarray,
        sequence_length: int,
        end_indices: np.ndarray,
    ) -> None:
        self.dynamic = dynamic
        self.external = external
        self.labels = labels
        self.sequence_length = sequence_length
        self.end_indices = end_indices.astype(int)

    def __len__(self) -> int:
        return len(self.end_indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        end_index = self.end_indices[index]
        start_index = end_index - self.sequence_length + 1
        return {
            "dynamic": torch.from_numpy(self.dynamic[start_index : end_index + 1]),
            "external": torch.from_numpy(self.external[start_index : end_index + 1]),
            "label": torch.from_numpy(self.labels[end_index]),
        }


def load_npz_bundle(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as bundle:
        return {key: bundle[key] for key in bundle.files}


def temporal_split_indices(
    num_steps: int,
    sequence_length: int,
    split_ratios: dict[str, float],
    gap: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    candidate_indices = np.arange(sequence_length - 1, num_steps)
    num_candidates = len(candidate_indices)
    num_train = int(num_candidates * split_ratios["train"])
    num_val = int(num_candidates * split_ratios["val"])

    train_indices = candidate_indices[: max(num_train - gap, 1)]
    val_start = min(num_train + gap, num_candidates)
    val_end = min(num_train + num_val - gap, num_candidates)
    val_indices = candidate_indices[val_start:val_end]
    test_start = min(num_train + num_val + gap, num_candidates)
    test_indices = candidate_indices[test_start:]

    if len(val_indices) == 0 or len(test_indices) == 0:
        raise ValueError("Temporal split produced an empty validation or test set. Reduce the gap or adjust ratios.")

    return train_indices, val_indices, test_indices
