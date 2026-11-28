"""Render diagrams/system_architecture.png (run: python diagrams/make_architecture.py)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).with_name("system_architecture.png")
C_TRAIN, C_ART, C_SERVE, C_MON = "#DCE8F5", "#FCEBC7", "#DFF2E1", "#F8DDDD"
EDGE = {"#DCE8F5": "#4C78A8", "#FCEBC7": "#C9952B", "#DFF2E1": "#54A24B", "#F8DDDD": "#E45756"}

fig, ax = plt.subplots(figsize=(13, 7.4))
ax.set_xlim(0, 130)
ax.set_ylim(0, 74)
ax.axis("off")


def box(x, y, w, h, title, sub="", color=C_TRAIN, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=color,
                                ec=EDGE[color], lw=1.2))
    ax.text(x + w / 2, y + h / 2 + (1.3 if sub else 0), title, ha="center", va="center", fontsize=fs, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.6, sub, ha="center", va="center", fontsize=6.6, color="#333")
    return (x, y, w, h)


def arrow(a, b, side_a="r", side_b="l", label="", ls="-"):
    def pt(bx, side):
        x, y, w, h = bx
        return {"r": (x + w + 0.4, y + h / 2), "l": (x - 0.4, y + h / 2), "t": (x + w / 2, y + h + 0.4),
                "b": (x + w / 2, y - 0.4)}[side]
    p, q = pt(a, side_a), pt(b, side_b)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1.0, color="#444", ls=ls))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 1, label, fontsize=6.3, ha="center", color="#444")


def lane(y, h, label, color):
    ax.add_patch(FancyBboxPatch((0.5, y), 129, h, boxstyle="round,pad=0,rounding_size=1.5", fc=color, ec="none",
                                alpha=0.25))
    ax.text(1.5, y + h - 1.6, label, fontsize=9, weight="bold", color=EDGE[color], va="top")


lane(49, 24, "OFFLINE TRAINING PIPELINE  (python -m src.data_pipeline / src.train / src.evaluate)", C_TRAIN)
lane(26, 21, "ONLINE INFERENCE PIPELINE  (uvicorn serving.app:app)  +  BATCH CLI", C_SERVE)
lane(1, 23, "MONITORING, BENCHMARKING & OPERATIONS", C_MON)

# Training lane
a1 = box(3, 56, 15, 9, "1. Data acquisition", "download_data.py\nmirrors + MD5 verify")
a2 = box(21, 56, 15, 9, "2. Data validation", "schema, NaN/inf, dupes\n1,081 exact dupes dropped")
a3 = box(39, 56, 16, 9, "3. Chronological split", "train 70% | val 15% | test 15%\nby Time, no overlap")
a4 = box(58, 56, 16, 9, "4. Preprocessing", "features.py + Pipeline\nimpute/scale fit on TRAIN only")
a5 = box(77, 61, 15, 7, "5. Baselines", "Dummy, LogReg(balanced)")
a6 = box(77, 51.5, 15, 7.5, "6. LightGBM", "cost-sensitive, random\nsearch on val PR-AUC")
a7 = box(95, 56, 15, 9, "7. Threshold + eval", "cost-min threshold on VAL\nfrozen, then TEST once")
a8 = box(113, 56, 14, 9, "8. Serialize", "joblib bundle:\npipeline+thr+meta", C_ART)
for s, t in [(a1, a2), (a2, a3), (a3, a4), (a6, a7), (a7, a8)]:
    arrow(s, t)
arrow(a4, a5)
arrow(a4, a6)
arrow(a5, a7)

# Artifact store (bridges lanes)
a9 = box(108, 33, 19, 11, "9. Artifact store", "artifacts/serialized_model.joblib\nmodel_metadata.json (sha256)\nreference_profile.json", C_ART)
arrow(a8, a9, "b", "t")

# Serving lane
c0 = box(3, 34, 14, 9, "Client / payment\nswitch", "", C_SERVE)
c1 = box(21, 34, 17, 9, "11. Pydantic validation", "strict types, extra=forbid,\nno NaN/inf, range limits", C_SERVE)
c2 = box(42, 34, 17, 9, "10. FastAPI service", "/health /predict\n/predict/batch /metrics", C_SERVE)
c3 = box(63, 34, 17, 9, "ModelService", "loaded ONCE at startup,\nchecksum + smoke test", C_SERVE)
c4 = box(84, 40.6, 19, 5.6, "12. Prediction response", "prob, label, threshold, version", C_SERVE)
c5 = box(84, 28.2, 19, 7.4, "Fallback (503)", "ROUTE_TO_RULES_ENGINE\n_OR_MANUAL_REVIEW", C_SERVE)
arrow(c0, c1, label="JSON")
arrow(c1, c2, label="valid")
arrow(c2, c3)
arrow(c3, c4)
arrow(c3, c5, label="", ls="--")
arrow(a9, c3, "l", "r")
ax.text(93.5, 36.6, "load once (no retraining)", fontsize=6.3, ha="center", color="#444")
ax.text(29.5, 31.5, "invalid -> 400/422", fontsize=6.3, ha="center", color="#B03A2E")

# Monitoring lane
d1 = box(3, 6, 20, 12, "13. Latency benchmark", "serving/benchmark.py\n1,000 HTTP requests\np50/p95/p99, req/s, rec/s", C_MON)
d2 = box(27, 6, 22, 12, "14. Drift monitoring", "src/drift_monitor.py\nPSI + KS vs training reference\nscore PSI, alert rate", C_MON)
d3 = box(53, 6, 22, 12, "15. Logging & alerting", "JSON logs (request_id),\n/metrics counters,\nthreshold-based alerts", C_MON)
d4 = box(79, 6, 22, 12, "Delayed-label feedback", "chargebacks / analyst outcomes\n-> PR-AUC, recall over time\n(concept drift)", C_MON)
d5 = box(105, 6, 22, 12, "Retrain & rollback", "retrain on fresh window,\nrevalidate vs champion,\nversioned artifacts", C_MON)
arrow(c2, d1, "b", "t", ls="--")
arrow(c2, d3, "b", "t", ls="--")
arrow(a9, d2, "b", "t", ls="--")
for s, t in [(d1, d2), (d2, d3), (d3, d4), (d4, d5)]:
    arrow(s, t)
ax.add_patch(FancyArrowPatch((127.5, 18.5), (127.5, 55.5), connectionstyle="arc3,rad=0", arrowstyle="-|>",
                             mutation_scale=10, lw=1.0, color="#E45756", ls="--"))
ax.text(128.6, 22, "retrain\ntrigger", fontsize=6.3, color="#E45756", rotation=90)

fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("wrote", OUT)
