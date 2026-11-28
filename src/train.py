"""Train the baseline and primary models, tune on validation, pick a threshold, export.

Run:  python -m src.train

Leakage contract (enforced by construction):
* Only data/splits/train.csv is used to fit any estimator or transformer.
* data/splits/val.csv is used for hyperparameter selection and threshold selection.
* data/splits/test.csv is NOT read by this module at all (see src/evaluate.py).
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import (
    ARTIFACT_DIR,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    DATASET_MD5,
    DATASET_NAME,
    DATASET_PRIMARY_URL,
    MAX_FALSE_POSITIVE_RATE,
    METADATA_PATH,
    MODEL_FEATURES,
    MODEL_NAME,
    MODEL_PATH,
    MODEL_VERSION,
    RANDOM_STATE,
    RAW_INPUT_FEATURES,
    REPORT_DIR,
    TARGET,
)
from src.data_pipeline import load_splits
from src.features import engineer_features, feature_names_out

log = logging.getLogger("train")


def make_preprocessor() -> Pipeline:
    """Raw transaction fields -> model features. Fitted parts: imputer + scaler (train only)."""
    return Pipeline(
        [
            ("engineer", FunctionTransformer(engineer_features, feature_names_out=feature_names_out)),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )


def make_pipeline(estimator) -> Pipeline:
    return Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])


def expected_cost(y, p, thr) -> float:
    tn, fp, fn, tp = confusion_matrix(y, (p >= thr).astype(int), labels=[0, 1]).ravel()
    return float(fn * COST_FALSE_NEGATIVE + fp * COST_FALSE_POSITIVE)


def threshold_table(y, p) -> pd.DataFrame:
    """Precision/recall/FPR/cost for a grid of thresholds (validation set)."""
    rows = []
    n_neg, n_pos = int((y == 0).sum()), int((y == 1).sum())
    for thr in np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), np.quantile(p, np.linspace(0.99, 1, 200))])):
        pred = p >= thr
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = n_pos - tp
        rows.append(
            {
                "threshold": float(thr),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else 1.0,
                "recall": tp / n_pos,
                "fpr": fp / n_neg,
                "cost": fn * COST_FALSE_NEGATIVE + fp * COST_FALSE_POSITIVE,
            }
        )
    t = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)
    t["f1"] = 2 * t.precision * t.recall / (t.precision + t.recall).replace(0, np.nan)
    return t


def select_threshold(y, p) -> tuple[float, dict, pd.DataFrame]:
    """Minimise expected business cost subject to FPR <= MAX_FALSE_POSITIVE_RATE.

    Ties in cost are broken towards the *lower* threshold (higher recall), because the
    cost of a missed fraud is 20x the cost of a review.
    """
    table = threshold_table(y, p)
    feasible = table[table.fpr <= MAX_FALSE_POSITIVE_RATE]
    best_cost = feasible.cost.min()
    chosen = feasible[feasible.cost == best_cost].sort_values("threshold").iloc[0]
    # Round to 3 dp so the threshold is a readable, reproducible operating point.
    thr = float(np.floor(chosen.threshold * 1000) / 1000)
    return thr, chosen.to_dict(), table


def tune_lightgbm(Xtr, ytr, Xva, yva, n_iter: int = 20):
    neg_pos = float((ytr == 0).sum() / (ytr == 1).sum())
    space = {
        "n_estimators": [200, 400, 700],
        "learning_rate": [0.02, 0.05, 0.1],
        "num_leaves": [15, 31, 63],
        "min_child_samples": [20, 50, 100],
        "subsample": [0.7, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [0.0, 1.0, 5.0],
        # Stabilisers: with <0.2 % positives, unbounded leaf values can explode once the
        # trees become very confident (observed: val PR-AUC collapsing to ~0.05). Bounding
        # the leaf step and requiring a minimum hessian per leaf prevents that.
        "max_delta_step": [1.0, 2.0, 5.0],
        "min_child_weight": [0.1, 1.0, 5.0],
        # cost-sensitive weighting of the fraud class: none, moderate (sqrt) and full ratio
        "scale_pos_weight": [1.0, round(np.sqrt(neg_pos), 1), round(neg_pos, 1)],
    }
    results = []
    best = None
    for i, params in enumerate(ParameterSampler(space, n_iter=n_iter, random_state=RANDOM_STATE)):
        est = LGBMClassifier(
            objective="binary",
            subsample_freq=1,
            random_state=RANDOM_STATE,
            n_jobs=2,
            verbose=-1,
            **params,
        )
        pipe = make_pipeline(est)
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xva)[:, 1]
        ap = average_precision_score(yva, p)
        res = {**params, "val_pr_auc": round(ap, 5), "val_roc_auc": round(roc_auc_score(yva, p), 5),
               "fit_seconds": round(time.perf_counter() - t0, 1)}
        results.append(res)
        log.info("config %02d  val PR-AUC=%.4f  %s", i, ap, params)
        if best is None or ap > best[0]:
            best = (ap, params, pipe)
    return best, results, neg_pos


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train, val, _test_not_used = load_splits()
    del _test_not_used  # the test partition is deliberately never touched here
    Xtr, ytr = train[RAW_INPUT_FEATURES], train[TARGET].to_numpy()
    Xva, yva = val[RAW_INPUT_FEATURES], val[TARGET].to_numpy()

    # --- Baselines --------------------------------------------------------------
    dummy = make_pipeline(DummyClassifier(strategy="most_frequent")).fit(Xtr, ytr)
    logreg = make_pipeline(
        LogisticRegression(class_weight="balanced", C=0.1, max_iter=5000, random_state=RANDOM_STATE)
    ).fit(Xtr, ytr)
    p_lr_val = logreg.predict_proba(Xva)[:, 1]
    lr_thr, lr_row, _ = select_threshold(yva, p_lr_val)
    log.info("LogReg val PR-AUC=%.4f, cost-optimal thr=%.3f", average_precision_score(yva, p_lr_val), lr_thr)

    # --- Primary model: cost-sensitive LightGBM, tuned on validation PR-AUC -------
    (best_ap, best_params, lgbm), search, neg_pos = tune_lightgbm(Xtr, ytr, Xva, yva)
    p_val = lgbm.predict_proba(Xva)[:, 1]
    thr, chosen_row, table = select_threshold(yva, p_val)
    log.info("Best LightGBM val PR-AUC=%.4f params=%s  -> threshold %.3f", best_ap, best_params, thr)

    # --- Export -----------------------------------------------------------------
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metadata = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "trained_at_utc": trained_at,
        "estimator": "lightgbm.LGBMClassifier inside sklearn Pipeline",
        "hyperparameters": best_params,
        "decision_threshold": thr,
        "threshold_policy": (
            f"min expected cost (FN={COST_FALSE_NEGATIVE}, FP={COST_FALSE_POSITIVE}) "
            f"s.t. validation FPR <= {MAX_FALSE_POSITIVE_RATE}"
        ),
        "raw_input_features": RAW_INPUT_FEATURES,
        "model_features": MODEL_FEATURES,
        "training_rows": int(len(train)),
        "training_fraud": int(ytr.sum()),
        "neg_pos_ratio_train": round(neg_pos, 2),
        "validation_pr_auc": round(best_ap, 5),
        "validation_at_threshold": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in chosen_row.items()},
        "dataset": {"name": DATASET_NAME, "source": DATASET_PRIMARY_URL, "md5": DATASET_MD5},
        "training_range_amount": [float(train.Amount.min()), float(train.Amount.max())],
        "training_range_pca_abs_max": float(train[[f"V{i}" for i in range(1, 29)]].abs().max().max()),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    bundle = {
        "pipeline": lgbm,
        "threshold": thr,
        "raw_input_features": RAW_INPUT_FEATURES,
        "model_version": MODEL_VERSION,
        "metadata": metadata,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    metadata["artifact_sha256"] = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    joblib.dump({"dummy": dummy, "logreg": logreg, "logreg_threshold": lr_thr}, ARTIFACT_DIR / "baselines.joblib", compress=3)

    (REPORT_DIR / "training_results.json").write_text(
        json.dumps(
            {
                "hyperparameter_search": {
                    "strategy": "random search, 20 configs, scored by validation PR-AUC",
                    "results": sorted(search, key=lambda r: -r["val_pr_auc"]),
                },
                "selected_params": best_params,
                "validation": {
                    "lightgbm_pr_auc": round(best_ap, 5),
                    "lightgbm_roc_auc": round(roc_auc_score(yva, p_val), 5),
                    "logreg_pr_auc": round(average_precision_score(yva, p_lr_val), 5),
                    "logreg_roc_auc": round(roc_auc_score(yva, p_lr_val), 5),
                    "logreg_threshold": lr_thr,
                    "lightgbm_threshold": thr,
                    "lightgbm_at_threshold": chosen_row,
                    "lightgbm_at_0.5": threshold_table(yva, p_val).iloc[
                        (threshold_table(yva, p_val).threshold - 0.5).abs().argmin()
                    ].to_dict(),
                },
            },
            indent=2,
            default=float,
        )
    )
    table.to_csv(REPORT_DIR / "validation_threshold_table.csv", index=False)
    log.info("Saved %s (%.1f KB)", MODEL_PATH, MODEL_PATH.stat().st_size / 1024)


if __name__ == "__main__":
    main()
