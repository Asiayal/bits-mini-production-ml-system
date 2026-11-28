"""Leakage-safety tests for ingestion, de-duplication and splitting (synthetic data, fast)."""
import numpy as np
import pandas as pd
import pytest

from src.config import PCA_FEATURES, RAW_INPUT_FEATURES, SPLIT_DIR, TARGET
from src.data_pipeline import chronological_split, deduplicate, validate_schema
from src.features import engineer_features


def synthetic(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=PCA_FEATURES)
    df["Time"] = np.sort(rng.uniform(0, 172_800, n))
    df["Amount"] = rng.exponential(80, n)
    df[TARGET] = (rng.uniform(size=n) < 0.02).astype(int)
    return df[[*RAW_INPUT_FEATURES, TARGET]]


def test_split_is_chronological_and_disjoint():
    df = synthetic()
    tr, va, te = chronological_split(df.sample(frac=1, random_state=1))  # shuffled input
    assert len(tr) + len(va) + len(te) == len(df)
    assert tr.Time.max() <= va.Time.min() <= va.Time.max() <= te.Time.min()
    assert abs(len(tr) / len(df) - 0.70) < 0.01 and abs(len(te) / len(df) - 0.15) < 0.01


def test_deduplicate_removes_exact_copies():
    df = synthetic(200)
    dup = pd.concat([df, df.iloc[:10]])
    assert len(deduplicate(dup)) == 200


def test_schema_validation_rejects_bad_input():
    df = synthetic(50)
    with pytest.raises(ValueError):
        validate_schema(df.drop(columns=["V3"]))
    bad = df.copy()
    bad.loc[0, "Amount"] = -1
    with pytest.raises(ValueError):
        validate_schema(bad)
    bad = df.copy()
    bad.loc[0, "V1"] = np.inf
    with pytest.raises(ValueError):
        validate_schema(bad)


def test_feature_engineering_is_stateless_and_target_free():
    df = synthetic(100)
    feats = engineer_features(df)
    assert TARGET not in feats.columns and "Time" not in feats.columns
    # Row-wise: a row's features don't depend on other rows (no fitted state, no leakage).
    one = engineer_features(df.iloc[[5]])
    pd.testing.assert_frame_equal(one, feats.iloc[[5]])
    # Hour encoding is cyclic: t and t + 24h map to the same point.
    shifted = df.iloc[[5]].copy()
    shifted["Time"] += 86_400
    np.testing.assert_allclose(engineer_features(shifted).values, one.values)


@pytest.mark.skipif(not (SPLIT_DIR / "train.csv").exists(), reason="run src.data_pipeline first")
def test_real_splits_have_no_overlap_and_contain_fraud():
    parts = {n: pd.read_csv(SPLIT_DIR / f"{n}.csv") for n in ("train", "val", "test")}
    keys = {n: set(map(tuple, p[RAW_INPUT_FEATURES].round(8).to_numpy())) for n, p in parts.items()}
    assert not keys["train"] & keys["test"] and not keys["train"] & keys["val"] and not keys["val"] & keys["test"]
    assert all(p[TARGET].sum() >= 30 for p in parts.values())
    assert parts["train"].Time.max() <= parts["val"].Time.min()
