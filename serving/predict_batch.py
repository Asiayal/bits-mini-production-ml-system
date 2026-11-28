"""Batch CLI scorer: vectorised inference over an unseen CSV, preserving record IDs.

Usage:
    python -m serving.predict_batch --input data/splits/test.csv --output reports/batch_predictions.csv

The input must contain Time, V1..V28, Amount. An id column (``--id-col``, default
``transaction_id``) is carried through; if absent, the row number is used. Any label column
in the file is ignored. Rows that fail validation are written with status=REJECTED rather
than silently dropped or scored as legitimate.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from serving.model_service import ModelService
from serving.schemas import MAX_ABS_PCA, MAX_AMOUNT
from src.config import RAW_INPUT_FEATURES

log = logging.getLogger("predict_batch")


def validate_frame(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of valid rows (same rules as the API schema)."""
    missing = [c for c in RAW_INPUT_FEATURES if c not in df.columns]
    if missing:
        raise SystemExit(f"Input is missing required columns: {missing}")
    X = df[RAW_INPUT_FEATURES].apply(pd.to_numeric, errors="coerce")
    ok = np.isfinite(X.to_numpy()).all(axis=1)
    ok &= (X["Amount"] >= 0) & (X["Amount"] <= MAX_AMOUNT) & (X["Time"] >= 0)
    ok &= (X[[f"V{i}" for i in range(1, 29)]].abs() <= MAX_ABS_PCA).all(axis=1)
    return pd.Series(ok, index=df.index)


def run(input_path: str, output_path: str, id_col: str = "transaction_id", chunksize: int = 50_000) -> dict:
    svc = ModelService()
    svc.load()
    if not svc.loaded:
        raise SystemExit(f"Model unavailable ({svc.load_error}); refusing to score. Route batch to manual review.")
    t0 = time.perf_counter()
    n_total = n_valid = n_flag = 0
    first = True
    for chunk in pd.read_csv(input_path, chunksize=chunksize):
        ids = chunk[id_col] if id_col in chunk.columns else pd.Series(chunk.index, index=chunk.index)
        mask = validate_frame(chunk)
        out = pd.DataFrame({"record_id": ids.values, "status": np.where(mask, "SCORED", "REJECTED")})
        out["fraud_probability"] = np.nan
        out["prediction"] = "manual_review"
        if mask.any():
            X = chunk.loc[mask, RAW_INPUT_FEATURES].astype(float)
            p = svc.pipeline.predict_proba(X)[:, 1]
            out.loc[mask.values, "fraud_probability"] = np.round(p, 6)
            out.loc[mask.values, "prediction"] = np.where(p >= svc.threshold, "fraudulent", "legitimate")
            n_flag += int((p >= svc.threshold).sum())
        out["model_version"] = svc.version
        out["decision_threshold"] = svc.threshold
        out.to_csv(output_path, mode="w" if first else "a", header=first, index=False)
        first = False
        n_total += len(chunk)
        n_valid += int(mask.sum())
    secs = time.perf_counter() - t0
    summary = {
        "input": input_path, "output": output_path, "rows": n_total, "scored": n_valid,
        "rejected": n_total - n_valid, "flagged_fraud": n_flag, "seconds": round(secs, 3),
        "records_per_second": round(n_total / secs, 1), "model_version": svc.version,
    }
    log.info(json.dumps(summary))
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--id-col", default="transaction_id")
    ap.add_argument("--chunksize", type=int, default=50_000)
    a = ap.parse_args()
    print(json.dumps(run(a.input, a.output, a.id_col, a.chunksize), indent=2))


if __name__ == "__main__":
    main()
