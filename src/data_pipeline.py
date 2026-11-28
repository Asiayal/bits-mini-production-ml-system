"""Ingestion, validation, de-duplication and leak-free chronological splitting.

Run:  python -m src.data_pipeline
Writes data/splits/{train,val,test}.parquet-equivalent CSVs and reports/data_profile.json.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src.config import (
    RAW_DATA_PATH,
    RAW_INPUT_FEATURES,
    REPORT_DIR,
    SPLIT_DIR,
    TARGET,
    TRAIN_FRAC,
    VAL_FRAC,
)

log = logging.getLogger(__name__)

EXPECTED_COLUMNS = [*RAW_INPUT_FEATURES, TARGET]


def load_raw(path=RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Fail fast if the raw file does not match the expected contract."""
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be binary 0/1")
    if (df["Amount"] < 0).any():
        raise ValueError("Negative amounts found")
    if not np.isfinite(df[RAW_INPUT_FEATURES].to_numpy()).all():
        raise ValueError("Non-finite values in features")


def profile(df: pd.DataFrame) -> dict:
    feat_dupes = int(df.duplicated(subset=RAW_INPUT_FEATURES).sum())
    full_dupes = int(df.duplicated().sum())
    conflicting = int(
        df.groupby(RAW_INPUT_FEATURES, sort=False)[TARGET].nunique().gt(1).sum()
    )
    n_fraud = int(df[TARGET].sum())
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "legitimate": int(len(df) - n_fraud),
        "fraud": n_fraud,
        "fraud_pct": round(100 * n_fraud / len(df), 4),
        "missing_values_total": int(df.isna().sum().sum()),
        "exact_duplicate_rows": full_dupes,
        "duplicate_feature_vectors": feat_dupes,
        "feature_vectors_with_conflicting_labels": conflicting,
        "time_span_hours": round(float(df["Time"].max() - df["Time"].min()) / 3600, 2),
        "amount_mean_legit": round(float(df.loc[df[TARGET] == 0, "Amount"].mean()), 2),
        "amount_mean_fraud": round(float(df.loc[df[TARGET] == 1, "Amount"].mean()), 2),
        "amount_median_legit": round(float(df.loc[df[TARGET] == 0, "Amount"].median()), 2),
        "amount_median_fraud": round(float(df.loc[df[TARGET] == 1, "Amount"].median()), 2),
        "amount_max": round(float(df["Amount"].max()), 2),
        "zero_amount_rows": int((df["Amount"] == 0).sum()),
    }


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows (keep first occurrence in time order).

    Exact duplicates are the same transaction recorded twice. Keeping both copies lets a
    copy land in train and another in test, which inflates test scores (leakage). Done
    before splitting, and it uses no label statistics, so it cannot leak by itself.
    """
    return df.sort_values("Time", kind="stable").drop_duplicates(keep="first").reset_index(drop=True)


def chronological_split(df: pd.DataFrame):
    """Split by transaction time: earliest 70 % train, next 15 % validation, last 15 % test.

    The dataset is ordered by ``Time`` (seconds over a 48-hour window), so a time cutoff
    simulates training on the past and scoring the future, preventing look-ahead bias.
    """
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    i_train = int(n * TRAIN_FRAC)
    i_val = int(n * (TRAIN_FRAC + VAL_FRAC))
    train, val, test = df.iloc[:i_train], df.iloc[i_train:i_val], df.iloc[i_val:]
    # Partitions must not overlap in time (ties at the boundary go to the earlier split).
    assert train["Time"].max() <= val["Time"].min()
    assert val["Time"].max() <= test["Time"].min()
    return train.copy(), val.copy(), test.copy()


def split_summary(parts: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for name, part in parts.items():
        out[name] = {
            "rows": int(len(part)),
            "fraud": int(part[TARGET].sum()),
            "fraud_pct": round(100 * part[TARGET].mean(), 4),
            "time_start_h": round(part["Time"].min() / 3600, 2),
            "time_end_h": round(part["Time"].max() / 3600, 2),
        }
    return out


def cross_partition_overlap(parts: dict[str, pd.DataFrame]) -> dict:
    """Count identical feature vectors shared between partitions (should be 0)."""
    keys = {k: set(map(tuple, v[RAW_INPUT_FEATURES].round(10).to_numpy())) for k, v in parts.items()}
    return {
        "train_val": len(keys["train"] & keys["val"]),
        "train_test": len(keys["train"] & keys["test"]),
        "val_test": len(keys["val"] & keys["test"]),
    }


def build_splits(save: bool = True):
    raw = load_raw()
    raw_profile = profile(raw)
    clean = deduplicate(raw)
    train, val, test = chronological_split(clean)
    parts = {"train": train, "val": val, "test": test}
    summary = {
        "raw_profile": raw_profile,
        "rows_after_dedup": int(len(clean)),
        "fraud_after_dedup": int(clean[TARGET].sum()),
        "split_strategy": "chronological (Time-ordered) 70/15/15",
        "splits": split_summary(parts),
        "cross_partition_feature_overlap": cross_partition_overlap(parts),
    }
    if save:
        SPLIT_DIR.mkdir(parents=True, exist_ok=True)
        for name, part in parts.items():
            part.to_csv(SPLIT_DIR / f"{name}.csv", index=False)
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (REPORT_DIR / "data_profile.json").write_text(json.dumps(summary, indent=2))
    return train, val, test, summary


def load_splits():
    return tuple(pd.read_csv(SPLIT_DIR / f"{n}.csv") for n in ("train", "val", "test"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    *_, s = build_splits()
    print(json.dumps(s, indent=2))
