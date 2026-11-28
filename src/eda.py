"""Exploratory data analysis: writes figures to reports/figures/ and eda_summary.json.

Run:  python -m src.eda
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import FIGURE_DIR, PCA_FEATURES, REPORT_DIR, TARGET  # noqa: E402
from src.data_pipeline import load_raw  # noqa: E402

LEGIT_C, FRAUD_C = "#4C78A8", "#E45756"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    legit, fraud = df[df[TARGET] == 0], df[df[TARGET] == 1]

    # 1. Class imbalance + amount + time-of-day panel
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    counts = df[TARGET].value_counts().sort_index()
    ax[0].bar(["Legitimate (0)", "Fraud (1)"], counts.values, color=[LEGIT_C, FRAUD_C])
    ax[0].set_yscale("log")
    ax[0].set_title("Class distribution (log scale)")
    for i, v in enumerate(counts.values):
        ax[0].text(i, v * 1.1, f"{v:,}\n({100 * v / len(df):.3f}%)", ha="center", fontsize=8)
    ax[0].set_ylim(1, counts.max() * 8)

    bins = np.linspace(0, np.log1p(df["Amount"].max()), 50)
    ax[1].hist(np.log1p(legit["Amount"]), bins=bins, density=True, alpha=0.6, color=LEGIT_C, label="Legitimate")
    ax[1].hist(np.log1p(fraud["Amount"]), bins=bins, density=True, alpha=0.6, color=FRAUD_C, label="Fraud")
    ax[1].set_xlabel("log(1 + Amount)")
    ax[1].set_title("Transaction amount (density)")
    ax[1].legend(frameon=False)

    hour_l = (legit["Time"] % 86400) / 3600
    hour_f = (fraud["Time"] % 86400) / 3600
    hb = np.arange(0, 25, 1)
    ax[2].hist(hour_l, bins=hb, density=True, alpha=0.6, color=LEGIT_C, label="Legitimate")
    ax[2].hist(hour_f, bins=hb, density=True, alpha=0.6, color=FRAUD_C, label="Fraud")
    ax[2].set_xlabel("Hour of day (from Time mod 24h)")
    ax[2].set_title("Time-of-day pattern (density)")
    ax[2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "eda_overview.png", dpi=200)
    plt.close(fig)

    # 2. Most separating PCA features (standardised mean difference)
    smd = {
        c: abs(fraud[c].mean() - legit[c].mean()) / np.sqrt(0.5 * (fraud[c].var() + legit[c].var()))
        for c in PCA_FEATURES
    }
    top = sorted(smd, key=smd.get, reverse=True)[:6]
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.4))
    for a, c in zip(axes, top):
        lo, hi = np.percentile(df[c], [0.5, 99.5])
        b = np.linspace(min(lo, fraud[c].min()), hi, 40)
        a.hist(legit[c].clip(b[0], b[-1]), bins=b, density=True, alpha=0.6, color=LEGIT_C)
        a.hist(fraud[c].clip(b[0], b[-1]), bins=b, density=True, alpha=0.6, color=FRAUD_C)
        a.set_title(f"{c} (SMD={smd[c]:.2f})", fontsize=8)
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "eda_top_features.png", dpi=200)
    plt.close(fig)

    # 3. Fraud count per hour over the 48h window (shows temporal ordering is real)
    fig, ax = plt.subplots(figsize=(7, 2.4))
    hrs = (df["Time"] // 3600).astype(int)
    vol = df.groupby(hrs).size()
    fr = df[df[TARGET] == 1].groupby(hrs[df[TARGET] == 1]).size().reindex(vol.index, fill_value=0)
    ax.plot(vol.index, vol.values, color=LEGIT_C, label="All transactions / hour")
    ax2 = ax.twinx()
    ax2.bar(fr.index, fr.values, color=FRAUD_C, alpha=0.6, label="Fraud / hour")
    ax.set_xlabel("Hours since start of capture window")
    ax.set_ylabel("Transactions")
    ax2.set_ylabel("Frauds")
    for x, lab in [(36.92, "train|val"), (42.03, "val|test")]:
        ax.axvline(x, color="k", ls="--", lw=0.8)
        ax.text(x, vol.max() * 0.95, lab, fontsize=7, ha="right")
    ax.set_title("Volume and fraud count over time, with chronological split cutoffs")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "eda_timeline.png", dpi=200)
    plt.close(fig)

    corr = df[[*PCA_FEATURES, "Amount", TARGET]].corr()[TARGET].drop(TARGET)
    summary = {
        "top_separating_features_smd": {c: round(smd[c], 3) for c in top},
        "top_abs_corr_with_target": corr.abs().sort_values(ascending=False).head(8).round(3).to_dict(),
        "pca_features_pairwise_max_abs_corr": round(
            float(df[PCA_FEATURES].corr().where(~np.eye(28, dtype=bool)).abs().max().max()), 4
        ),
        "night_share_legit_0_6h": round(float(((hour_l >= 0) & (hour_l < 6)).mean()), 4),
        "night_share_fraud_0_6h": round(float(((hour_f >= 0) & (hour_f < 6)).mean()), 4),
    }
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
