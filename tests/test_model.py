"""Artifact integrity, serialization round-trip and feature-ordering tests."""
import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

from serving.model_service import ModelService, ModelUnavailableError
from src.config import METADATA_PATH, MODEL_FEATURES, MODEL_PATH, RAW_INPUT_FEATURES

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run `python -m src.train` first")


def test_bundle_contents():
    b = joblib.load(MODEL_PATH)
    assert {"pipeline", "threshold", "raw_input_features", "model_version", "metadata"} <= b.keys()
    assert b["raw_input_features"] == RAW_INPUT_FEATURES
    assert 0 < b["threshold"] < 1
    meta = json.loads(METADATA_PATH.read_text())
    assert meta["decision_threshold"] == b["threshold"]
    assert meta["model_features"] == MODEL_FEATURES


def test_preprocessor_is_fitted_with_training_statistics():
    b = joblib.load(MODEL_PATH)
    scaler = b["pipeline"].named_steps["preprocess"].named_steps["scale"]
    assert scaler.n_samples_seen_ == b["metadata"]["training_rows"]  # fitted on train only
    assert list(b["pipeline"].named_steps["preprocess"].get_feature_names_out()) == MODEL_FEATURES


def test_service_loads_and_scores(rows):
    svc = ModelService()
    svc.load()
    assert svc.loaded, svc.load_error
    legit, fraud = rows
    p = svc.predict_proba([legit[RAW_INPUT_FEATURES].to_dict(), fraud[RAW_INPUT_FEATURES].to_dict()])
    assert p.shape == (2,) and np.all((p >= 0) & (p <= 1))


def test_feature_order_consistency(rows):
    """Shuffled dict keys / column order must give identical scores."""
    svc = ModelService()
    svc.load()
    rec = rows[1][RAW_INPUT_FEATURES].to_dict()
    shuffled = dict(sorted(rec.items(), key=lambda kv: kv[0][::-1]))
    assert svc.predict_proba([rec])[0] == svc.predict_proba([shuffled])[0]
    X = pd.DataFrame([rec])[RAW_INPUT_FEATURES]
    assert svc.pipeline.predict_proba(X[RAW_INPUT_FEATURES[::-1]][RAW_INPUT_FEATURES])[0, 1] == svc.predict_proba([rec])[0]


def test_missing_artifact_degrades(tmp_path):
    svc = ModelService(model_path=tmp_path / "nope.joblib", metadata_path=tmp_path / "nope.json")
    svc.load()
    assert not svc.loaded and "FileNotFoundError" in svc.load_error
    with pytest.raises(ModelUnavailableError):
        svc.predict_proba([{c: 0.0 for c in RAW_INPUT_FEATURES}])


def test_corrupt_artifact_degrades(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a pickle")
    svc = ModelService(model_path=bad, metadata_path=tmp_path / "none.json")
    svc.load()
    assert not svc.loaded


def test_tampered_artifact_rejected_by_checksum(tmp_path):
    copy = tmp_path / "m.joblib"
    shutil.copy(MODEL_PATH, copy)
    with open(copy, "ab") as fh:
        fh.write(b"\0")
    svc = ModelService(model_path=copy, metadata_path=METADATA_PATH)
    svc.load()
    assert not svc.loaded and "checksum" in svc.load_error


def test_artifact_with_wrong_feature_order_rejected(tmp_path):
    b = joblib.load(MODEL_PATH)
    b["raw_input_features"] = RAW_INPUT_FEATURES[::-1]
    p = tmp_path / "wrong.joblib"
    joblib.dump(b, p)
    svc = ModelService(model_path=p, metadata_path=tmp_path / "none.json")
    svc.load()
    assert not svc.loaded and "feature order" in svc.load_error


def test_batch_cli_preserves_ids_and_rejects_bad_rows(tmp_path, rows):
    from serving.predict_batch import run

    legit, fraud = rows
    df = pd.DataFrame([legit[RAW_INPUT_FEATURES], fraud[RAW_INPUT_FEATURES], legit[RAW_INPUT_FEATURES]])
    df.iloc[2, df.columns.get_loc("Amount")] = np.nan
    df.insert(0, "transaction_id", ["a1", "b2", "c3"])
    src, out = tmp_path / "in.csv", tmp_path / "out.csv"
    df.to_csv(src, index=False)
    summary = run(str(src), str(out))
    res = pd.read_csv(out)
    assert list(res.record_id) == ["a1", "b2", "c3"]
    assert list(res.status) == ["SCORED", "SCORED", "REJECTED"]
    assert res.prediction.iloc[2] == "manual_review"
    assert summary["rejected"] == 1
