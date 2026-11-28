"""Data-drift monitoring: PSI + Kolmogorov-Smirnov against the training reference.

Run:  python -m src.drift_monitor

1. Builds a *reference profile* from the training partition (decile bin edges and
   proportions per feature + model-score distribution) -> artifacts/reference_profile.json.
   In production only this small file is needed; raw training data stays offline.
2. Compares later batches against it:
     * validation partition (hours 37-42)   - real, later traffic
     * test partition (hours 42-48)          - real, later traffic
     * SIMULATED shifted batch (test partition with Amount x3 and V14 shifted by +1 sd),
       clearly labelled, to show that the alerting logic fires when it should.
Output -> reports/drift_report.json and reports/figures/drift_psi.png.

PSI thresholds (<0.10 low, 0.10-0.20 moderate, >0.20 significant) are conventional
starting points and must be recalibrated on live traffic.
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

from src.config import (  # noqa: E402
    FIGURE_DIR,
    KS_PVALUE_ALERT,
    KS_STAT_ALERT,
    MODEL_PATH,
    PSI_HIGH,
    PSI_LOW,
    RAW_INPUT_FEATURES,
    REFERENCE_PROFILE_PATH,
    REPORT_DIR,
    TARGET,
)
from src.data_pipeline import load_splits  # noqa: E402
from src.features import engineer_features  # noqa: E402

EPS = 1e-4
N_BINS = 10


def monitored_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Features we monitor: model inputs after engineering, plus raw Amount for readability."""
    f = engineer_features(df)
    f["Amount"] = df["Amount"].to_numpy()
    return f


def build_reference(values: np.ndarray) -> dict:
    edges = np.unique(np.quantile(values, np.linspace(0, 1, N_BINS + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    counts = np.histogram(values, bins=edges)[0]
    return {"edges": edges.tolist(), "proportions": (counts / counts.sum()).tolist()}


def psi(ref: dict, values: np.ndarray) -> float:
    edges = np.array(ref["edges"])
    expected = np.clip(np.array(ref["proportions"]), EPS, None)
    actual = np.clip(np.histogram(values, bins=edges)[0] / len(values), EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_level(v: float) -> str:
    return "low" if v < PSI_LOW else ("moderate" if v < PSI_HIGH else "significant")


def compare(reference: dict, ref_frame: pd.DataFrame, batch: pd.DataFrame, scores_ref, scores_batch, thr) -> dict:
    feats = {}
    for col in ref_frame.columns:
        p = psi(reference["features"][col], batch[col].to_numpy())
        ks = ks_2samp(ref_frame[col].to_numpy(), batch[col].to_numpy())
        feats[col] = {
            "psi": round(p, 4),
            "psi_level": psi_level(p),
            "ks_stat": round(float(ks.statistic), 4),
            "ks_pvalue": float(f"{ks.pvalue:.3g}"),
            "ks_alert": bool(ks.pvalue < KS_PVALUE_ALERT and ks.statistic > KS_STAT_ALERT),
        }
    score_psi = psi(reference["model_score"], scores_batch)
    return {
        "rows": int(len(batch)),
        "features": feats,
        "n_psi_moderate": sum(v["psi_level"] == "moderate" for v in feats.values()),
        "n_psi_significant": sum(v["psi_level"] == "significant" for v in feats.values()),
        "n_ks_alerts": sum(v["ks_alert"] for v in feats.values()),
        "prediction_drift": {
            "score_psi": round(score_psi, 4),
            "score_psi_level": psi_level(score_psi),
            "alert_rate": round(float((scores_batch >= thr).mean()), 5),
            "reference_alert_rate": round(float((scores_ref >= thr).mean()), 5),
        },
    }


def main() -> None:
    train, val, test = load_splits()
    bundle = joblib.load(MODEL_PATH)
    pipe, thr = bundle["pipeline"], bundle["threshold"]
    ref_frame = monitored_frame(train)
    s_ref = pipe.predict_proba(train[RAW_INPUT_FEATURES])[:, 1]
    reference = {
        "model_version": bundle["model_version"],
        "reference": "training partition",
        "rows": int(len(train)),
        "features": {c: build_reference(ref_frame[c].to_numpy()) for c in ref_frame.columns},
        "model_score": build_reference(s_ref),
        "fraud_rate": float(train[TARGET].mean()),
        "alert_rate": float((s_ref >= thr).mean()),
    }
    REFERENCE_PROFILE_PATH.write_text(json.dumps(reference, default=lambda x: None if not np.isfinite(x) else x))

    simulated = test.copy()
    simulated["Amount"] = simulated["Amount"] * 3.0
    simulated["V14"] = simulated["V14"] + train["V14"].std()

    batches = {"validation (real, h37-42)": val, "test (real, h42-48)": test,
               "SIMULATED shift (test, Amount x3, V14 +1sd)": simulated}
    report = {"thresholds": {"psi_low": PSI_LOW, "psi_high": PSI_HIGH, "ks_pvalue": KS_PVALUE_ALERT,
                             "ks_stat": KS_STAT_ALERT}, "batches": {}}
    for name, b in batches.items():
        report["batches"][name] = compare(reference, ref_frame, monitored_frame(b), s_ref,
                                          pipe.predict_proba(b[RAW_INPUT_FEATURES])[:, 1], thr)
        if "SIMULATED" not in name:
            report["batches"][name]["actual_fraud_rate"] = round(float(b[TARGET].mean()), 5)
    # Seasonality-aware comparison: real batches cover only part of the day, so compare them
    # with training rows from the SAME hours of day. This separates "different time of day"
    # (expected) from genuine drift.
    hour_tr = (train["Time"] % 86_400) / 3600
    report["seasonal_matched_reference"] = {}
    for name, b in [("validation (real, h37-42)", val), ("test (real, h42-48)", test)]:
        hb = (b["Time"] % 86_400) / 3600
        matched = train[(hour_tr >= hb.min()) & (hour_tr <= hb.max())]
        mref_frame = monitored_frame(matched)
        mref = {c: build_reference(mref_frame[c].to_numpy()) for c in mref_frame.columns}
        bf = monitored_frame(b)
        vals = {c: round(psi(mref[c], bf[c].to_numpy()), 4) for c in mref_frame.columns
                if c not in ("hour_sin", "hour_cos")}
        report["seasonal_matched_reference"][name] = {
            "reference_hours": [round(float(hb.min()), 2), round(float(hb.max()), 2)],
            "reference_rows": int(len(matched)),
            "n_psi_moderate": sum(PSI_LOW <= v < PSI_HIGH for v in vals.values()),
            "n_psi_significant": sum(v >= PSI_HIGH for v in vals.values()),
            "max_psi_feature": max(vals, key=vals.get),
            "max_psi": max(vals.values()),
            "psi": vals,
        }
        print(name, "matched:", {k: v for k, v in report["seasonal_matched_reference"][name].items() if k != "psi"})
    (REPORT_DIR / "drift_report.json").write_text(json.dumps(report, indent=2))

    # Figure: PSI per feature for the three batches (top 12 by max PSI)
    df = pd.DataFrame({n: {f: v["psi"] for f, v in r["features"].items()} for n, r in report["batches"].items()})
    # hour_sin/hour_cos are excluded from the chart: their PSI (3-5) reflects that each later
    # batch covers only part of the day (expected seasonality) and would flatten the scale.
    df = df.drop(index=["hour_sin", "hour_cos"])
    df = df.loc[df.max(axis=1).sort_values(ascending=False).index[:12]]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    x = np.arange(len(df))
    for i, (col, c) in enumerate(zip(df.columns, ["#4C78A8", "#72B7B2", "#E45756"])):
        ax.bar(x + (i - 1) * 0.27, df[col], width=0.27, label=col, color=c)
    ax.axhline(PSI_LOW, color="#F2CF5B", ls="--", lw=1, label="PSI 0.10 (moderate)")
    ax.axhline(PSI_HIGH, color="#B279A2", ls="--", lw=1, label="PSI 0.20 (significant)")
    ax.set_xticks(x, df.index, rotation=0, fontsize=8)
    ax.set_ylabel("PSI vs training reference")
    ax.set_title("Feature drift (PSI) vs training reference (time-of-day features excluded; see report)")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "drift_psi.png", dpi=200)
    plt.close(fig)

    for name, r in report["batches"].items():
        top = sorted(r["features"].items(), key=lambda kv: -kv[1]["psi"])[:4]
        print(f"{name}: moderate={r['n_psi_moderate']} significant={r['n_psi_significant']} "
              f"ks_alerts={r['n_ks_alerts']} score={r['prediction_drift']}")
        print("   top:", [(k, v["psi"], v["ks_stat"]) for k, v in top])


if __name__ == "__main__":
    main()
