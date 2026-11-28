"""Final evaluation on the untouched chronological test partition.

Run:  python -m src.evaluate
The decision threshold is read from the frozen artifact (chosen on validation); the test
labels are used only to *report* metrics, never to choose anything.
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (  # noqa: E402
    ARTIFACT_DIR,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    FIGURE_DIR,
    MODEL_FEATURES,
    MODEL_PATH,
    RANDOM_STATE,
    RAW_INPUT_FEATURES,
    REPORT_DIR,
    TARGET,
)
from src.data_pipeline import load_splits  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def metrics_at(y, p, thr) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": thr,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "fpr": fp / (fp + tn),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "expected_cost": float(fn * COST_FALSE_NEGATIVE + fp * COST_FALSE_POSITIVE),
        "alerts_per_10k": float(1e4 * (tp + fp) / len(y)),
    }


def bootstrap_ci(y, p, thr, n=1000, seed=RANDOM_STATE) -> dict:
    """95 % percentile bootstrap CIs. With only ~50 test frauds, point estimates are noisy."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    stats = {"pr_auc": [], "recall": [], "precision": []}
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])  # stratified
        yy, pp = y[idx], p[idx]
        pred = pp >= thr
        stats["pr_auc"].append(average_precision_score(yy, pp))
        stats["recall"].append(pred[yy == 1].mean())
        stats["precision"].append(yy[pred].mean() if pred.any() else 0.0)
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in stats.items()}


def rnd(d: dict) -> dict:
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _, val, test = load_splits()
    Xva, yva = val[RAW_INPUT_FEATURES], val[TARGET].to_numpy()
    Xte, yte = test[RAW_INPUT_FEATURES], test[TARGET].to_numpy()

    bundle = joblib.load(MODEL_PATH)
    base = joblib.load(ARTIFACT_DIR / "baselines.joblib")
    thr = bundle["threshold"]
    lgbm = bundle["pipeline"]

    p = {
        "dummy": base["dummy"].predict_proba(Xte)[:, 1],
        "logreg": base["logreg"].predict_proba(Xte)[:, 1],
        "lightgbm": lgbm.predict_proba(Xte)[:, 1],
    }
    p_val_lgbm = lgbm.predict_proba(Xva)[:, 1]

    results = {
        "test_rows": int(len(yte)),
        "test_fraud": int(yte.sum()),
        "frozen_threshold": thr,
        "validation": {"lightgbm@frozen": rnd(metrics_at(yva, p_val_lgbm, thr))},
        "test": {
            "dummy_most_frequent@0.5": rnd(metrics_at(yte, p["dummy"], 0.5)),
            "logreg_balanced@0.5": rnd(metrics_at(yte, p["logreg"], 0.5)),
            f"logreg_balanced@{base['logreg_threshold']}(val-cost)": rnd(metrics_at(yte, p["logreg"], base["logreg_threshold"])),
            "lightgbm@0.5": rnd(metrics_at(yte, p["lightgbm"], 0.5)),
            f"lightgbm@{thr}(frozen)": rnd(metrics_at(yte, p["lightgbm"], thr)),
        },
        "test_bootstrap_95ci_lightgbm@frozen": bootstrap_ci(yte, p["lightgbm"], thr),
        "classification_report_lightgbm@frozen": classification_report(
            yte, (p["lightgbm"] >= thr).astype(int), target_names=["legitimate", "fraud"], digits=4, output_dict=True
        ),
    }
    # Threshold comparison on TEST (reporting only; the threshold was frozen beforehand)
    results["test_threshold_comparison"] = [
        rnd({k: v for k, v in metrics_at(yte, p["lightgbm"], t).items() if k in
             ("threshold", "precision", "recall", "f1", "fpr", "tp", "fp", "fn", "expected_cost")})
        for t in (0.01, 0.03, thr, 0.1, 0.2, 0.5, 0.8)
    ]
    imp = lgbm.named_steps["model"].feature_importances_
    gain = lgbm.named_steps["model"].booster_.feature_importance("gain")
    results["feature_importance_gain_top10"] = {
        MODEL_FEATURES[i]: round(float(gain[i] / gain.sum()), 4) for i in np.argsort(-gain)[:10]
    }
    results["feature_importance_split_top5"] = {MODEL_FEATURES[i]: int(imp[i]) for i in np.argsort(-imp)[:5]}
    (REPORT_DIR / "evaluation_results.json").write_text(json.dumps(results, indent=2, default=float))

    # ---------------- Figures ----------------
    colors = {"dummy": "#9D9D9D", "logreg": "#4C78A8", "lightgbm": "#E45756"}
    labels = {"dummy": "Dummy (majority)", "logreg": "LogReg (balanced)", "lightgbm": "LightGBM (cost-sensitive)"}
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4))
    for k in ("dummy", "logreg", "lightgbm"):
        pr, rc, _ = precision_recall_curve(yte, p[k])
        ax[0].step(rc, pr, where="post", color=colors[k], label=f"{labels[k]}  AP={average_precision_score(yte, p[k]):.3f}")
        fpr, tpr, _ = roc_curve(yte, p[k])
        ax[1].plot(fpr, tpr, color=colors[k], label=f"{labels[k]}  AUC={roc_auc_score(yte, p[k]):.3f}")
    m = metrics_at(yte, p["lightgbm"], thr)
    ax[0].scatter([m["recall"]], [m["precision"]], color="k", zorder=5, s=25, label=f"Operating point (t={thr})")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (test)")
    ax[0].legend(fontsize=7, frameon=False, loc="lower left")
    ax[1].plot([0, 1], [0, 1], "k:", lw=0.7)
    ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test)")
    ax[1].legend(fontsize=7, frameon=False, loc="lower right")
    cm = confusion_matrix(yte, (p["lightgbm"] >= thr).astype(int))
    ax[2].imshow(np.log1p(cm), cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax[2].text(j, i, f"{v:,}", ha="center", va="center", fontsize=11, color="white" if i == j == 0 else "black")
    ax[2].set_xticks([0, 1], ["Pred legit", "Pred fraud"])
    ax[2].set_yticks([0, 1], ["Actual legit", "Actual fraud"])
    ax[2].set_title(f"LightGBM confusion matrix (test, t={thr})")
    for s in ax[2].spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "evaluation_test.png", dpi=200)
    plt.close(fig)

    # Validation threshold analysis (the data the threshold was actually chosen on)
    tab = pd.read_csv(REPORT_DIR / "validation_threshold_table.csv")
    tab = tab[tab.threshold <= 0.99]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.0))
    ax[0].plot(tab.threshold, tab.precision, label="Precision", color="#4C78A8")
    ax[0].plot(tab.threshold, tab.recall, label="Recall", color="#E45756")
    ax[0].plot(tab.threshold, tab.f1, label="F1", color="#54A24B")
    ax[0].axvline(thr, color="k", ls="--", lw=0.8)
    ax[0].set_xscale("log")
    ax[0].set(xlabel="Threshold (log scale)", title="Validation: precision / recall vs threshold")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(tab.threshold, tab.cost, color="#72B7B2")
    ax[1].axvline(thr, color="k", ls="--", lw=0.8, label=f"Selected t={thr}")
    ax[1].set_xscale("log")
    ax[1].set(xlabel="Threshold (log scale)", ylabel=f"Cost = {COST_FALSE_NEGATIVE:.0f}*FN + {COST_FALSE_POSITIVE:.0f}*FP",
              title="Validation: expected business cost")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "threshold_selection_val.png", dpi=200)
    plt.close(fig)

    print(json.dumps({k: results[k] for k in ("frozen_threshold", "validation", "test", "test_bootstrap_95ci_lightgbm@frozen",
                                               "feature_importance_gain_top10")}, indent=2, default=float))


if __name__ == "__main__":
    main()
