import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MODEL_PATH, RAW_INPUT_FEATURES, SPLIT_DIR  # noqa: E402


def _sample_rows():
    """A few real test-partition rows if splits exist, else a synthetic legit-looking row."""
    path = SPLIT_DIR / "test.csv"
    if path.exists():
        df = pd.read_csv(path, nrows=20000)
        legit = df[df.Class == 0].iloc[0]
        fraud = df[df.Class == 1].iloc[0] if (df.Class == 1).any() else legit
        return legit, fraud
    row = pd.Series({c: 0.0 for c in RAW_INPUT_FEATURES})
    row["Time"], row["Amount"] = 3600.0, 25.0
    return row, row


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
