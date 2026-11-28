import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MODEL_PATH, RAW_INPUT_FEATURES, SPLIT_DIR  # noqa: E402


def _sample_rows():
    """One legitimate and one fraudulent real transaction (from splits, or committed samples)."""
    path = SPLIT_DIR / "test.csv"
    if path.exists():
        df = pd.read_csv(path, nrows=20000)
        legit = df[df.Class == 0].iloc[0]
        fraud = df[df.Class == 1].iloc[0] if (df.Class == 1).any() else legit
        return legit, fraud
    # Fresh clone without data: fall back to the committed real sample transactions.
    import json

    legit = json.loads((ROOT / "serving" / "sample_request_legit.json").read_text())
    fraud = json.loads((ROOT / "serving" / "sample_request.json").read_text())
    return pd.Series({c: legit[c] for c in RAW_INPUT_FEATURES}), pd.Series({c: fraud[c] for c in RAW_INPUT_FEATURES})


@pytest.fixture(scope="session")
def rows():
    return _sample_rows()


@pytest.fixture
def valid_payload(rows):
    legit, _ = rows
    return {"transaction_id": "t-legit", **{c: float(legit[c]) for c in RAW_INPUT_FEATURES}}


@pytest.fixture
def fraud_payload(rows):
    _, fraud = rows
    return {"transaction_id": "t-fraud", **{c: float(fraud[c]) for c in RAW_INPUT_FEATURES}}


@pytest.fixture(scope="session")
def client():
    if not MODEL_PATH.exists():
        pytest.skip("model artifact missing; run `python -m src.train` first")
    from fastapi.testclient import TestClient

    from serving.app import app

    with TestClient(app) as c:
        yield c
