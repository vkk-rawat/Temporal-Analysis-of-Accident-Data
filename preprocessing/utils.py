from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_parent_dir(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def persist_json(data: dict[str, Any], path: str | Path) -> None:
    target = ensure_parent_dir(path)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unsupported type for JSON serialization: {type(value)!r}")


def cyclical_encoding(series: pd.Series, period: int, prefix: str) -> pd.DataFrame:
    radians = 2.0 * np.pi * series.astype(float) / float(period)
    return pd.DataFrame(
        {
            f"{prefix}_sin": np.sin(radians),
            f"{prefix}_cos": np.cos(radians),
        },
        index=series.index,
    )


def load_holiday_dates(path: str | Path | None) -> pd.DatetimeIndex:
    if path is None or not Path(path).exists():
        return pd.DatetimeIndex([], name="holiday")

    frame = pd.read_csv(path)
    if "date" not in frame.columns:
        raise ValueError("Holiday CSV must contain a 'date' column.")
    values = pd.to_datetime(frame["date"]).dt.normalize().drop_duplicates().sort_values()
    return pd.DatetimeIndex(values, name="holiday")


def normalize_series(values: pd.Series) -> pd.Series:
    std = values.std(ddof=0)
    if std == 0 or np.isnan(std):
        return pd.Series(np.zeros(len(values), dtype=float), index=values.index)
    return (values - values.mean()) / std
