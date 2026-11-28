"""Model loading, artifact validation and vectorised scoring (no training code here)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import METADATA_PATH, MODEL_PATH, RAW_INPUT_FEATURES

log = logging.getLogger("serving.model")

REQUIRED_KEYS = {"pipeline", "threshold", "raw_input_features", "model_version", "metadata"}


class ModelUnavailableError(RuntimeError):
    """Raised when scoring is impossible (artifact missing, invalid, or inference failure)."""


class ModelService:
    def __init__(self, model_path: str | Path | None = None, metadata_path: str | Path | None = None):
        self.model_path = Path(model_path or os.getenv("FRAUD_MODEL_PATH", MODEL_PATH))
        self.metadata_path = Path(metadata_path or os.getenv("FRAUD_METADATA_PATH", METADATA_PATH))
        self.pipeline = None
        self.threshold: float | None = None
        self.version: str | None = None
        self.name: str | None = None
        self.metadata: dict = {}
        self.load_error: str | None = None

    # ------------------------------------------------------------------ loading
    @property
    def loaded(self) -> bool:
        return self.pipeline is not None

    def load(self) -> None:
        """Load and validate the serialized bundle. Never trains. Records the error on failure."""
        try:
            if not self.model_path.exists():
                raise FileNotFoundError(f"model artifact not found: {self.model_path}")
            # Verify integrity BEFORE unpickling: never deserialise an unverified file.
            self._verify_checksum()
            bundle = joblib.load(self.model_path)
            self._validate(bundle)
            self.pipeline = bundle["pipeline"]
            self.threshold = float(bundle["threshold"])
            self.version = bundle["model_version"]
            self.metadata = bundle["metadata"]
            self.name = self.metadata.get("model_name", "fraud-model")
            self.load_error = None
            log.info("Loaded %s v%s (threshold=%.3f) from %s", self.name, self.version, self.threshold, self.model_path)
        except Exception as exc:  # keep the service up in degraded mode
            self.pipeline = None
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.error("Model load failed: %s", self.load_error)

    def _verify_checksum(self) -> None:
        if not self.metadata_path.exists():
            log.warning("No metadata file at %s; skipping checksum verification", self.metadata_path)
            return
        expected = json.loads(self.metadata_path.read_text()).get("artifact_sha256")
        if expected:
            actual = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError("artifact checksum does not match model_metadata.json")

    def _validate(self, bundle) -> None:
        if not isinstance(bundle, dict) or not REQUIRED_KEYS <= bundle.keys():
            raise ValueError(f"artifact missing keys: {REQUIRED_KEYS - set(getattr(bundle, 'keys', lambda: [])())}")
        if list(bundle["raw_input_features"]) != RAW_INPUT_FEATURES:
            raise ValueError("artifact feature order does not match serving contract")
        thr = float(bundle["threshold"])
        if not 0.0 < thr < 1.0:
            raise ValueError(f"invalid threshold {thr}")
        if self.metadata_path.exists():
            meta = json.loads(self.metadata_path.read_text())
            if meta.get("model_version") != bundle["model_version"]:
                raise ValueError("metadata/model version mismatch")
        # Smoke test: one synthetic row must produce a finite probability.
        probe = pd.DataFrame([[0.0] * len(RAW_INPUT_FEATURES)], columns=RAW_INPUT_FEATURES)
        p = bundle["pipeline"].predict_proba(probe)[:, 1]
        if not np.isfinite(p).all():
            raise ValueError("smoke-test prediction is not finite")

    # ------------------------------------------------------------------ scoring
    def predict_proba(self, records: list[dict]) -> np.ndarray:
        if not self.loaded:
            raise ModelUnavailableError(self.load_error or "model not loaded")
        try:
            # Build the frame with the exact training column order, regardless of JSON key order.
            X = pd.DataFrame.from_records(records, columns=RAW_INPUT_FEATURES).astype(float)
            p = self.pipeline.predict_proba(X)[:, 1]
        except Exception as exc:
            raise ModelUnavailableError(f"inference failed: {type(exc).__name__}: {exc}") from exc
        if not np.isfinite(p).all():
            raise ModelUnavailableError("model returned non-finite scores")
        return p

    def range_warnings(self, rec: dict) -> list[str]:
        """Flag valid-but-unusual inputs (scored normally, surfaced for monitoring)."""
        w = []
        lo, hi = self.metadata.get("training_range_amount", [0, float("inf")])
        if rec["Amount"] > hi:
            w.append(f"Amount {rec['Amount']:.2f} exceeds training max {hi:.2f}; score is an extrapolation")
        pca_max = self.metadata.get("training_range_pca_abs_max", float("inf"))
        out = [f"V{i}" for i in range(1, 29) if abs(rec[f"V{i}"]) > pca_max]
        if out:
            w.append(f"{', '.join(out)} outside training range (|v|>{pca_max:.1f})")
        return w

    def risk_band(self, p: float) -> str:
        if p >= max(0.5, self.threshold or 0.5):
            return "high"
        if p >= (self.threshold or 0.5):
            return "medium"
        return "low"
