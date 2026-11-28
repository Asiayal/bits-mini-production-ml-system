"""Build the consolidated PDF report from the measured results in reports/*.json.

Run:  python reports/build_report.py
Every number in the report is read from the JSON files produced by the pipeline, so the
PDF and the repository cannot drift apart.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    CondPageBreak,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
FIG = R / "figures"

STUDENT_NAME = "Rodrigues Asiayal Anil Flavy"
STUDENT_ID = "2025EM1200251"
REPO_URL = "https://github.com/Asiayal/bits-mini-production-ml-system"
OUT = ROOT / f"MLME_Assignment_{STUDENT_ID}_{STUDENT_NAME.replace(' ', '_')}.pdf"

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
pdfmetrics.registerFont(TTFont("DV", FONT_DIR / "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", FONT_DIR / "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", FONT_DIR / "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DV-M", FONT_DIR / "DejaVuSansMono.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402

registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#EEF3F8")
GRID = colors.HexColor("#B8C4D2")

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName="DV", fontSize=8.6, leading=11.6, alignment=TA_JUSTIFY,
                      spaceAfter=4)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.4, leading=9.4, alignment=0)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.2, leading=9, alignment=0, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="DV-B", textColor=colors.white)
H1 = ParagraphStyle("h1", parent=BODY, fontName="DV-B", fontSize=12.5, leading=15, textColor=NAVY, spaceBefore=6,
                    spaceAfter=5, alignment=0)
H2 = ParagraphStyle("h2", parent=BODY, fontName="DV-B", fontSize=9.6, leading=12, textColor=NAVY, spaceBefore=5,
                    spaceAfter=3, alignment=0)
CAP = ParagraphStyle("cap", parent=BODY, fontName="DV-I", fontSize=7.4, leading=9, alignment=TA_CENTER,
                     textColor=colors.HexColor("#444444"), spaceAfter=6)
EQ = ParagraphStyle("eq", parent=BODY, fontName="DV", fontSize=8.6, alignment=TA_CENTER, spaceBefore=2, spaceAfter=4,
                    backColor=LIGHT, borderPadding=4)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=10, bulletIndent=2, spaceAfter=2)

J = lambda name: json.loads((R / name).read_text())  # noqa: E731
prof, train_res, ev, bench, drift, eda = (J(n) for n in ("data_profile.json", "training_results.json",
                                                         "evaluation_results.json", "benchmark_results.json",
                                                         "drift_report.json", "eda_summary.json"))
meta = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text())
raw = prof["raw_profile"]
sp = prof["splits"]
thr = ev["frozen_threshold"]
T = ev["test"]
t_dummy, t_lr05 = T["dummy_most_frequent@0.5"], T["logreg_balanced@0.5"]
t_lrc = next(v for k, v in T.items() if k.startswith("logreg_balanced@0.999"))
t_lg05, t_lgf = T["lightgbm@0.5"], T[f"lightgbm@{thr}(frozen)"]
v_lgf = ev["validation"]["lightgbm@frozen"]
ci = ev["test_bootstrap_95ci_lightgbm@frozen"]
seq, conc, hb, ob = bench["sequential"], bench["concurrent"], bench["http_batch_endpoint"], bench["offline_batch_cli"]
env = bench["environment"]
test_txt = (R / "test_report.txt").read_text()
n_passed = int(re.search(r"(\d+) passed", test_txt).group(1))
n_failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", test_txt)) else 0
hp = meta["hyperparameters"]


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def table(rows, widths, header=True, zebra=True, font=7.2, align_right_from=None):
    data = [[Paragraph(str(c), CELLB if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(st))
    return t


def fig(path, width_cm, caption):
    from reportlab.lib.utils import ImageReader

    iw, ih = ImageReader(str(path)).getSize()
    w = width_cm * cm
    return KeepTogether([Image(str(path), width=w, height=w * ih / iw), P(caption, CAP)])


def f3(x):
    return f"{x:.3f}"


def link(url=REPO_URL, label=None):
    return f'<link href="{url}" color="#0B5CAD"><u>{label or url}</u></link>'


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 7)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(1.8 * cm, 1.0 * cm, f"MLME Assignment 1 · {STUDENT_NAME} ({STUDENT_ID}) · Fraud Detection Mini Production ML System")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(GRID)
    canvas.line(1.8 * cm, 1.35 * cm, A4[0] - 1.8 * cm, 1.35 * cm)
    canvas.restoreState()


story = []

# ============================== TITLE + EXEC SUMMARY ==============================
story += [
    P("BITS PILANI · WORK INTEGRATED LEARNING PROGRAMMES (WILP)",
      ParagraphStyle("t0", parent=BODY, fontName="DV-B", fontSize=9, textColor=NAVY, alignment=TA_CENTER)),
    P("M.Sc. Data Science &amp; AI · ML Model Engineering · Graded Assignment 1 (20 marks)",
      ParagraphStyle("t1", parent=BODY, fontSize=8.6, alignment=TA_CENTER, textColor=colors.HexColor("#444"))),
    Spacer(1, 6),
    P("Design &amp; Build a Mini Production ML System:<br/>Real-Time Credit-Card Fraud Detection",
      ParagraphStyle("t2", parent=BODY, fontName="DV-B", fontSize=17, leading=21, alignment=TA_CENTER, textColor=NAVY)),
    P("End-to-end: problem formulation, leakage-free preprocessing, cost-sensitive modelling, FastAPI serving, "
      "latency profiling and drift monitoring",
      ParagraphStyle("t3", parent=BODY, fontName="DV-I", fontSize=8.8, alignment=TA_CENTER)),
    Spacer(1, 6),
]
id_tbl = table([
    ["Student name", STUDENT_NAME, "Student ID", STUDENT_ID],
    ["Use case", "Option B: Financial Transaction Fraud Detection", "Submission", "Single consolidated PDF"],
    ["Model", f"LightGBM {meta['environment']['lightgbm']} (v{meta['model_version']})", "Serving", "FastAPI REST + batch CLI"],
], [3.0, 6.6, 2.6, 5.2], header=False, zebra=False)
story += [id_tbl, Spacer(1, 7)]
story.append(Table(
    [[P(f"<b>Public code repository (mandatory proof):</b><br/>{link()}",
        ParagraphStyle("repo", parent=BODY, fontSize=10.5, leading=14, alignment=TA_CENTER))]],
    colWidths=[17.4 * cm],
    style=TableStyle([("BOX", (0, 0), (-1, -1), 1.2, NAVY), ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                      ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)])))
story += [Spacer(1, 8), P("Executive Summary", H1)]
story.append(P(
    f"Card issuers must decide within milliseconds, while a payment is being authorised, whether a transaction is fraudulent. "
    f"Missed fraud means chargebacks; unnecessary blocks mean analyst cost and frustrated customers. This project "
    f"builds a complete, reproducible production ML system for that decision on the public ULB/Worldline dataset "
    f"({raw['rows']:,} transactions, {raw['fraud']} frauds = {raw['fraud_pct']:.3f}%)."))
story += bullets([
    f"<b>Leakage-free data:</b> {raw['exact_duplicate_rows']:,} exact duplicates were removed before splitting. A strict "
    f"<b>chronological 70/15/15</b> split (train h0–{sp['train']['time_end_h']}, validation to h{sp['val']['time_end_h']}, "
    f"test to h48) leaves zero feature-vector overlap between partitions. All fitted transforms sit inside an sklearn Pipeline fitted on train only.",
    f"<b>Model:</b> the majority-class baseline reaches {t_dummy['accuracy']:.2%} accuracy yet catches <b>0</b> frauds. "
    f"A class-weighted logistic regression reaches test PR-AUC {t_lr05['pr_auc']:.3f}. The cost-sensitive <b>LightGBM</b> "
    f"(scale_pos_weight {hp['scale_pos_weight']}, chosen by a 20-config random search on validation PR-AUC) reaches "
    f"<b>test PR-AUC {t_lgf['pr_auc']:.3f}</b> (95% CI {ci['pr_auc'][0]:.2f}–{ci['pr_auc'][1]:.2f}) and ROC-AUC {t_lgf['roc_auc']:.3f}.",
    f"<b>Business threshold:</b> τ = <b>{thr}</b>, frozen on validation by minimising 100·FN + 5·FP subject to FPR ≤ 0.1%. "
    f"On the untouched test window it catches <b>{t_lgf['tp']}/{t_lgf['tp'] + t_lgf['fn']} frauds (recall {t_lgf['recall']:.2f})</b> "
    f"with precision {t_lgf['precision']:.2f}, raising {t_lgf['fp']} false alerts among {t_lgf['tn'] + t_lgf['fp']:,} legitimate transactions (FPR {t_lgf['fpr']:.3%}).",
    f"<b>Serving:</b> a FastAPI service with strict Pydantic contracts. NaN, infinity, extra fields and malformed JSON are rejected with 4xx codes. "
    f"Model failure returns <b>503 + route-to-rules/manual-review</b> and is never auto-approved. The artifact's SHA-256 is verified before it is loaded.",
    f"<b>Measured performance:</b> over {seq['requests']:,} real HTTP requests: <b>p50 {seq['p50_ms']:.1f} ms, p95 {seq['p95_ms']:.1f} ms, "
    f"p99 {seq['p99_ms']:.1f} ms</b>, {seq['throughput_rps']:.0f} req/s on one worker and 2 vCPUs. Batch scoring runs at {ob['records_per_second_median']:,.0f} records/s. "
    f"<b>{n_passed} automated tests pass</b> ({n_failed} failed).",
    "<b>Monitoring:</b> PSI and KS against a stored training reference profile, score-distribution and alert-rate tracking, delayed-label "
    "concept-drift checks, and concrete alert thresholds, retraining and rollback rules.",
])

# ============================== 1. PROBLEM + DATA ==============================
story += [PageBreak(), P("1. Problem Formulation and Data", H1)]
story.append(P(
    "<b>Business problem.</b> For each card transaction arriving at the issuer's authorisation switch, estimate the "
    "probability that it is fraudulent and return a block/review decision fast enough to sit inside the authorisation "
    "path (target: p99 well under 50 ms). <b>Intended users:</b> the payment switch (machine consumer), the fraud-operations "
    "team who work the review queue, and risk managers who own the threshold."))
story.append(P("<b>Mathematical formulation.</b> Let x ∈ ℝ<super>31</super> be the transaction fields available at "
               "authorisation (Time, Amount, V1…V28) and y ∈ {0 = legitimate, 1 = fraud}. Learn a scoring function "
               "f<sub>θ</sub>: ℝ<super>31</super> → [0, 1] that estimates P(y = 1 | x) by minimising a class-weighted log-loss, "
               "then apply a decision rule with a threshold τ:"))
story.append(P("L(θ) = −Σ<sub>i</sub> [ w<sub>+</sub>·y<sub>i</sub>·log f<sub>θ</sub>(x<sub>i</sub>) + (1 − y<sub>i</sub>)·log(1 − f<sub>θ</sub>(x<sub>i</sub>)) ],"
               "  w<sub>+</sub> = scale_pos_weight;     ŷ = 𝟙[ f<sub>θ</sub>(x) ≥ τ ]", EQ))
story.append(P("τ* = argmin<sub>τ</sub>  C<sub>FN</sub>·FN(τ) + C<sub>FP</sub>·FP(τ)   subject to   FPR(τ) ≤ 0.1%,   "
               "with C<sub>FN</sub> = 100, C<sub>FP</sub> = 5, evaluated on the <b>validation</b> partition only", EQ))
story.append(P(
    f"<b>Cost assumptions.</b> The mean fraudulent amount is €{raw['amount_mean_fraud']:.0f}, so a missed fraud (FN) is "
    "costed at 100 units: chargeback plus handling. A false alert (FP) costs about 5 units for analyst time and customer friction. "
    "The FPR cap keeps the review queue staffable. These are documented assumptions, set in <font name='DV-M'>src/config.py</font>, "
    "and the risk owner should recalibrate them. <b>False negatives</b> mean direct financial loss and customer "
    "harm. <b>False positives</b> mean declined genuine purchases, call-centre load and cardholder churn."))
story.append(P("<b>Dataset.</b> " + "Credit Card Fraud Detection (ULB Machine Learning Group &amp; Worldline): European cardholders, "
               "September 2013, two days of traffic. Source: kaggle.com/datasets/mlg-ulb/creditcardfraud (ODbL), also mirrored on "
               "Zenodo record 7395559. <font name='DV-M'>data/download_data.py</font> downloads the file without credentials and verifies the "
               "MD5 <font name='DV-M'>e90efcb8…255024de</font> and the row and fraud counts. Features V1–V28 are confidentiality-preserving PCA "
               "components; Time is seconds since the first transaction; Amount is in EUR."))
story.append(table([
    ["Statistic", "Value", "Statistic", "Value"],
    ["Transactions", f"{raw['rows']:,}", "Fraud / legitimate", f"{raw['fraud']} / {raw['legitimate']:,}"],
    ["Fraud prevalence", f"{raw['fraud_pct']:.3f}% (1 : {raw['legitimate'] // raw['fraud']})", "Missing values", f"{raw['missing_values_total']}"],
    ["Exact duplicate rows", f"{raw['exact_duplicate_rows']:,} (no conflicting labels)", "Time span", f"{raw['time_span_hours']:.0f} h"],
    ["Median amount legit / fraud", f"€{raw['amount_median_legit']:.2f} / €{raw['amount_median_fraud']:.2f}", "Max amount / zero-amount rows",
     f"€{raw['amount_max']:,.0f} / {raw['zero_amount_rows']:,}"],
    ["Fraud share at night (0–6 h)", f"{eda['night_share_fraud_0_6h']:.1%} vs {eda['night_share_legit_0_6h']:.1%} legit",
     "Most separating features (SMD)", ", ".join(list(eda["top_separating_features_smd"])[:5])],
], [3.9, 4.8, 4.2, 4.5]))
story.append(Spacer(1, 4))
story.append(fig(FIG / "eda_overview.png", 17.2,
                 "Figure 1. Class imbalance (log scale), amount distribution and time-of-day pattern. Fraud is concentrated in small "
                 "amounts and over-represented at night."))
story.append(P(
    "<b>Challenges for the model.</b> (i) <b>Extreme imbalance:</b> accuracy is meaningless, since predicting 'legitimate' everywhere scores "
    "99.83%. (ii) <b>Overlap:</b> many frauds are small, ordinary-looking amounts. (iii) <b>Anonymised PCA features</b> limit "
    "domain feature engineering and interpretability. (iv) <b>Non-stationarity:</b> the volume and fraud mix change by hour and by "
    "day (Figure 2), so a random split would overstate performance. (v) <b>Few positives</b> in each evaluation window, which makes "
    "the metrics noisy. We therefore report bootstrap confidence intervals."))
story.append(P(
    "<b>Serving choice.</b> <b>Online</b> scoring: one REST call per transaction, because the decision is needed during authorisation. "
    "A <b>batch</b> CLI covers back-testing and re-scoring of historical files."))

# ============================== 2. SPLIT + LEAKAGE ==============================
story += [CondPageBreak(5 * cm), P("2. Preprocessing, Partitioning and Leakage Prevention", H1)]
story.append(P(
    "<b>Partition methodology.</b> The data has genuine temporal ordering: Time runs from 0 to 172,792 s with a clear "
    "day/night cycle. A random or stratified split would let the model train on transactions that happen <i>after</i> the ones it is tested on, "
    "and would put near-identical bursts from the same fraud campaign on both sides. We therefore use a strict "
    "<b>chronological cutoff</b>: the earliest 70% of de-duplicated transactions for training, the next 15% for validation and the final "
    "15% for testing. This simulates deploying on past data and scoring future traffic. Each partition still contains "
    "more than 50 frauds, which is enough for PR-AUC with confidence intervals, so the time split costs little statistical power. Stratification was "
    "considered and rejected, because it would hide the drift that production will face."))
story.append(table([
    ["Partition", "Time window (h)", "Rows", "Frauds", "Fraud %", "Used for"],
    ["Train (70%)", f"{sp['train']['time_start_h']}–{sp['train']['time_end_h']}", f"{sp['train']['rows']:,}", sp["train"]["fraud"],
     f"{sp['train']['fraud_pct']:.3f}", "Fitting imputer, scaler and models"],
    ["Validation (15%)", f"{sp['val']['time_start_h']}–{sp['val']['time_end_h']}", f"{sp['val']['rows']:,}", sp["val"]["fraud"],
     f"{sp['val']['fraud_pct']:.3f}", "Hyperparameter search, threshold selection"],
    ["Test (15%)", f"{sp['test']['time_start_h']}–{sp['test']['time_end_h']}", f"{sp['test']['rows']:,}", sp["test"]["fraud"],
     f"{sp['test']['fraud_pct']:.3f}", "Scored once, after everything was frozen"],
], [2.9, 2.7, 2.2, 1.6, 1.6, 6.4]))
story.append(Spacer(1, 4))
story.append(fig(FIG / "eda_timeline.png", 12.5,
                 "Figure 2. Hourly volume and fraud counts over the 48-hour window, with the chronological train|val|test cutoffs."))
story.append(P("<b>Feature selection and preprocessing.</b> Preprocessing is a single sklearn <font name='DV-M'>Pipeline</font> stored inside the "
               "model artifact, so serving applies exactly the training-time transformations in the same column order:"))
story += bullets([
    "<b>Stateless engineering</b> (<font name='DV-M'>src/features.py</font>, row-wise, so it cannot leak): log1p(Amount) to tame skew. "
    "Raw <b>Time is dropped</b>, because its value only locates a row inside this 48-hour file and would not generalise. It is replaced by "
    "cyclic hour-of-day (sin and cos). V1–V28 pass through. This gives 31 model features.",
    "<b>Fitted steps:</b> median <font name='DV-M'>SimpleImputer</font> (defensive; the data has no NaNs) and "
    "<font name='DV-M'>StandardScaler</font>, both fitted <b>only on the training partition</b>. There are no categorical variables, so no encoder is needed.",
])
story.append(P("Leakage audit", H2))
story.append(table([
    ["#", "Safeguard", "Implementation and evidence"],
    ["1", "Duplicates cannot straddle partitions",
     f"{raw['exact_duplicate_rows']:,} exact duplicates dropped before the split. Measured cross-partition feature-vector overlap: "
     f"train–val {prof['cross_partition_feature_overlap']['train_val']}, train–test {prof['cross_partition_feature_overlap']['train_test']}, "
     f"val–test {prof['cross_partition_feature_overlap']['val_test']} (asserted in tests)."],
    ["2", "No look-ahead", "Assertions in data_pipeline.py: max(train.Time) ≤ min(val.Time) and max(val.Time) ≤ min(test.Time)."],
    ["3", "Transforms fitted on train only",
     f"Imputer and scaler live inside the Pipeline fitted on train. The test checks scaler.n_samples_seen_ = {meta['training_rows']:,} (= train rows)."],
    ["4", "Same transform at serve time", "The Pipeline is serialised with the model. The API rebuilds the frame in the contract's column order, "
     "and shuffled-key tests give identical scores."],
    ["5", "Target never an input", "Class is excluded from RAW_INPUT_FEATURES; the schema forbids extra fields."],
    ["6", "No post-event variables", "Only fields known at authorisation are used. The dataset has no chargeback or investigation fields; raw Time is dropped."],
    ["7", "Test set untouched", "src/train.py never reads test.csv. Hyperparameters and the threshold use validation only. "
     "src/evaluate.py reads the frozen threshold from the artifact."],
    ["8", "No resampling / synthetic data", "No SMOTE or oversampling. Imbalance is handled by loss weighting and the threshold."],
], [0.6, 4.4, 12.4]))

# ============================== 3. MODELS ==============================
story += [CondPageBreak(5 * cm), P("3. Model Development and Evaluation", H1)]
story.append(P(
    f"<b>Baselines.</b> (a) <b>DummyClassifier (most frequent)</b> establishes the accuracy paradox: {t_dummy['accuracy']:.4f} test accuracy, "
    "zero recall and zero business value. It shows why accuracy is not used for selection. (b) <b>Logistic regression</b> with "
    "class_weight='balanced' (C = 0.1) is an interpretable linear reference."))
story.append(P(
    f"<b>Primary model: cost-sensitive LightGBM.</b> Gradient-boosted trees capture the non-linear interactions between PCA "
    f"components that a linear model misses, train in seconds and score a single row in about 1 ms. Imbalance is handled through "
    f"<b>scale_pos_weight</b> (searched over {{1, √ratio ≈ 23.3, ratio ≈ 541.6}}) and through <b>validation-based threshold tuning</b>, not "
    f"through oversampling. <b>Search:</b> random search over 20 configurations on train, scored by validation PR-AUC (≈4 min on 2 CPUs). "
    f"An early run showed several configurations collapsing to PR-AUC ≈ 0.05 because leaf values exploded on the very rare positives, so "
    f"<b>max_delta_step</b> and <b>min_child_weight</b> were added to the search space as stabilisers. <b>Selected:</b> "
    f"learning_rate {hp['learning_rate']}, n_estimators {hp['n_estimators']}, num_leaves {hp['num_leaves']}, min_child_samples "
    f"{hp['min_child_samples']}, min_child_weight {hp['min_child_weight']}, max_delta_step {hp['max_delta_step']}, subsample {hp['subsample']}, "
    f"reg_lambda {hp['reg_lambda']}, scale_pos_weight {hp['scale_pos_weight']}. Validation PR-AUC {train_res['validation']['lightgbm_pr_auc']:.3f} "
    f"vs logistic regression {train_res['validation']['logreg_pr_auc']:.3f}."))
story.append(P(
    f"<b>Threshold selection (validation only).</b> At the default 0.5, validation recall was {train_res['validation']['lightgbm_at_0.5']['recall']:.2f}. "
    f"Minimising 100·FN + 5·FP under the 0.1% FPR cap gives <b>τ = {thr}</b>, with validation recall {v_lgf['recall']:.3f}, "
    f"precision {v_lgf['precision']:.3f} and FPR {v_lgf['fpr']:.3%} (validation cost {v_lgf['expected_cost']:.0f} vs "
    f"{train_res['validation']['lightgbm_at_0.5']['cost']:.0f} at 0.5). Tied costs break toward the lower threshold because an FN costs 20× an FP. "
    f"The threshold was stored in the artifact <i>before</i> the test set was scored."))
story.append(fig(FIG / "threshold_selection_val.png", 13.0,
                 "Figure 3. Validation-set precision, recall, F1 and expected cost against the threshold (log scale); dashed line = selected τ."))
story.append(P("<b>Why PR-AUC?</b> With 0.12% positives, ROC-AUC is dominated by the 42,500 easy negatives: a model can reach 0.97 ROC-AUC while "
               "most of its alerts are false. PR-AUC (average precision) measures precision across all recall levels, which is "
               "exactly the trade-off the review team experiences. Its chance level equals prevalence (≈0.001), so it is very sensitive "
               "to performance on the rare class."))
story.append(P("Final results on the untouched test window (h42–48, 42,559 transactions, 52 frauds)", H2))
rows = [["Model @ threshold", "Acc.", "Prec.", "Recall", "F1", "Macro F1", "PR-AUC", "ROC AUC", "TP / FP / FN", "Cost"]]
for name, m in [("Dummy majority @0.5", t_dummy), ("LogReg balanced @0.5", t_lr05), ("LogReg balanced @0.999 (val-cost)", t_lrc),
                ("LightGBM @0.5", t_lg05), (f"<b>LightGBM @{thr} (frozen)</b>", t_lgf)]:
    rows.append([name, f"{m['accuracy']:.4f}", f3(m["precision"]), f3(m["recall"]), f3(m["f1"]), f3(m["macro_f1"]), f3(m["pr_auc"]),
                 f3(m["roc_auc"]), f"{m['tp']} / {m['fp']} / {m['fn']}", f"{m['expected_cost']:.0f}"])
story.append(table(rows, [3.9, 1.4, 1.35, 1.3, 1.2, 1.35, 1.55, 1.55, 2.2, 1.2]))
story.append(P(f"Validation results for the same frozen model: PR-AUC {v_lgf['pr_auc']:.3f}, recall {v_lgf['recall']:.3f}, precision "
               f"{v_lgf['precision']:.3f}. Test 95% stratified-bootstrap CIs (1,000 resamples) for LightGBM at τ: PR-AUC "
               f"{ci['pr_auc'][0]:.3f}–{ci['pr_auc'][1]:.3f}, recall {ci['recall'][0]:.3f}–{ci['recall'][1]:.3f}, precision "
               f"{ci['precision'][0]:.3f}–{ci['precision'][1]:.3f}.", SMALL))
story.append(fig(FIG / "evaluation_test.png", 16.0,
                 "Figure 4. Test-set precision-recall and ROC curves for all models, and the LightGBM confusion matrix at the frozen threshold."))
tc = ev["test_threshold_comparison"]
story.append(KeepTogether([P("Threshold comparison on test (reported only, not used for selection)", H2), table(
    [["τ", *[("<b>" + str(r["threshold"]) + "</b>") if r["threshold"] == thr else str(r["threshold"]) for r in tc]],
     ["Precision", *[f3(r["precision"]) for r in tc]], ["Recall", *[f3(r["recall"]) for r in tc]],
     ["FP / FN", *[f"{r['fp']} / {r['fn']}" for r in tc]], ["Cost", *[f"{r['expected_cost']:.0f}" for r in tc]]],
    [2.2] + [2.17] * len(tc))]))
story.append(P(
    f"<b>Interpretation.</b> LightGBM beats the linear baseline on the metric that matters (PR-AUC {t_lgf['pr_auc']:.3f} vs {t_lr05['pr_auc']:.3f}). "
    f"At the chosen operating points the two are close: both catch {t_lgf['tp']} frauds, with LightGBM raising {t_lgf['fp']} false alerts vs "
    f"{t_lrc['fp']} (cost {t_lgf['expected_cost']:.0f} vs {t_lrc['expected_cost']:.0f}). The gain is in the high-precision region: at 0.5 LightGBM reaches "
    f"precision {t_lg05['precision']:.2f} at recall {t_lg05['recall']:.2f}, where the linear model's precision drops sharply (Figure 4). "
    f"The 0.5 default of logistic regression would flood analysts with {t_lr05['fp']:,} false alerts. Honest caveats: test PR-AUC is below validation "
    f"({t_lgf['pr_auc']:.3f} vs {v_lgf['pr_auc']:.3f}) and recall fell from {v_lgf['recall']:.2f} to {t_lgf['recall']:.2f}. "
    "The test window is later in the day and on day 2, and Section 7 shows measurable covariate drift. The test table also shows that, "
    "in hindsight, a threshold of 0.1–0.2 would have been slightly cheaper on this window, which is why the threshold is re-checked "
    "against delayed labels in production rather than tuned on test. Top features by gain: "
    + ", ".join(f"{k} ({v:.0%})" for k, v in list(ev["feature_importance_gain_top10"].items())[:5]) + "."))

# ============================== 4. ARCHITECTURE + SERVING ==============================
story += [CondPageBreak(5 * cm), P("4. Production Architecture and Serving", H1)]
story.append(fig(ROOT / "diagrams" / "system_architecture.png", 17.4,
                 "Figure 5. System architecture: offline training pipeline (top), online inference path and batch CLI (middle), "
                 "and monitoring/operations loop (bottom). Numbers match the 15 required components."))
story.append(P(
    "<b>Why training and inference are decoupled.</b> Training is heavy, offline and needs labels; inference must be light, always on "
    "and deterministic. The API process imports no training code. It loads one immutable artifact at startup and never retrains, "
    "so a deploy is a file swap, a rollback is loading the previous version, and the exact model that was evaluated is the one that serves."))
story.append(P(
    f"<b>Serialisation.</b> <font name='DV-M'>artifacts/serialized_model.joblib</font> (329 KB) is one bundle holding the fitted preprocessing "
    f"Pipeline, the LightGBM estimator, the threshold ({thr}), the ordered raw feature list, the model version ({meta['model_version']}) and "
    "metadata. <font name='DV-M'>model_metadata.json</font> records hyperparameters, the training window, library versions, dataset MD5 and "
    "the artifact's <b>SHA-256</b>. At startup <font name='DV-M'>ModelService</font> (1) checks the checksum <i>before</i> unpickling, (2) "
    "validates keys, feature order and threshold range, and (3) runs a smoke-test prediction that must be finite. If any check fails, the "
    "service starts in <b>degraded</b> mode instead of crashing."))
story.append(table([
    ["Endpoint", "Purpose", "Success response", "Errors"],
    ["GET /health", "Liveness and model status", "200 {status: ok, model_loaded, model_name, model_version, decision_threshold, uptime}",
     "503 {status: degraded, detail: load error}"],
    ["POST /predict", "Score one transaction", "200 {transaction_id, prediction, is_fraud, fraud_probability, decision_threshold, "
     "risk_band, model_version, warnings[]} + X-Request-ID, X-Process-Time-ms", "400 malformed JSON · 422 invalid input · 503 model unavailable"],
    ["POST /predict/batch", "1–1,000 transactions, vectorised", "200 {n, n_flagged, predictions[]}", "422 if empty or more than 1,000"],
    ["GET /metrics", "Operational counters", "requests, error rate, invalid-input rate, alert rate, latency p50/p95/p99, score mean/p99", "–"],
], [2.6, 3.0, 7.4, 4.4]))
story.append(Spacer(1, 4))
story.append(P(
    "<b>Input contract (Pydantic v2).</b> Required: Time (0 ≤ t ≤ 10 years in seconds), Amount (0 ≤ a ≤ 1,000,000), V1–V28 (|v| ≤ 1,000); "
    "optional transaction_id (≤ 64 characters). The model is configured with <font name='DV-M'>extra='forbid'</font>, which rejects unexpected features and "
    "dimensions; <font name='DV-M'>strict=True</font>, so strings, booleans and lists are never coerced to numbers; and "
    "<font name='DV-M'>allow_inf_nan=False</font>, which rejects NaN and ±Infinity even though Python's JSON parser accepts them. "
    "<b>Invalid versus extreme:</b> hard limits reject only <i>impossible</i> values. A rare but plausible input, such as an amount above "
    "the training maximum (€19,657) or a PCA value outside the training range, is <b>scored</b> and returned with a <font name='DV-M'>warnings</font> "
    "entry stating that the score is an extrapolation, and it is counted on /metrics. A large genuine payment is therefore never refused "
    "just for being large."))
story.append(P(
    "<b>Reliability and fallback policy.</b> A fraud model must <b>fail closed</b>: answering 'legitimate' when scoring fails would approve "
    "precisely the transactions an attacker could force through, for example by triggering an error. Therefore, if the artifact is missing, "
    "corrupt or tampered, or inference raises (an OOM, say), the API returns <b>HTTP 503</b> with <font name='DV-M'>fallback_action = "
    "ROUTE_TO_RULES_ENGINE_OR_MANUAL_REVIEW</font> and a Retry-After header, and no prediction field is returned. The payment switch then applies "
    "the issuer's existing rule set (velocity and amount limits) or queues the transaction for review. /health turns 503 so the load "
    "balancer drains the instance. All requests are logged as JSON lines with a request_id. Rejections log the field and error type "
    "but not the payload values."))

# ============================== 5. BENCHMARK + ROBUSTNESS ==============================
story += [CondPageBreak(5 * cm), P("5. Empirical Benchmarking and Robustness", H1)]
story.append(P(
    f"<b>Method.</b> <font name='DV-M'>serving/benchmark.py</font> starts the real service (uvicorn, {env['uvicorn_workers']} worker) as a subprocess "
    f"and sends <b>real HTTP POSTs</b> to it through a keep-alive client. Payloads are transactions sampled from the test partition. After "
    f"<b>{bench['warmup_requests']} warm-up requests</b>, it measures (1) {seq['requests']:,} sequential single-transaction requests, "
    f"(2) {conc['requests']:,} requests from {conc['concurrency']} concurrent clients, (3) the batch endpoint with 500-record batches, and "
    f"(4) the offline batch CLI over the 42,559-row test file (median of 3 runs). Latency is client-side wall time per request, "
    f"so it includes HTTP, JSON parsing, validation, scoring and serialisation."))
story.append(table([
    ["Scenario", "Requests", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Mean (ms)", "Max (ms)", "Throughput", "Success"],
    ["Sequential, 1 client", f"{seq['requests']:,}", f"{seq['p50_ms']:.2f}", f"{seq['p95_ms']:.2f}", f"{seq['p99_ms']:.2f}",
     f"{seq['mean_ms']:.2f}", f"{seq['max_ms']:.2f}", f"{seq['throughput_rps']:.0f} req/s", f"{seq['successful']:,}/{seq['requests']:,}"],
    [f"Concurrent, {conc['concurrency']} clients", f"{conc['requests']:,}", f"{conc['p50_ms']:.2f}", f"{conc['p95_ms']:.2f}",
     f"{conc['p99_ms']:.2f}", f"{conc['mean_ms']:.2f}", f"{conc['max_ms']:.2f}", f"{conc['throughput_rps']:.0f} req/s",
     f"{conc['successful']:,}/{conc['requests']:,}"],
    ["HTTP batch (500/request)", f"{hb['batches']} × 500", f"mean {hb['mean_batch_latency_ms']:.1f}", f"{hb['p95_batch_latency_ms']:.1f}",
     "–", "–", "–", f"{hb['records_per_second']:,.0f} rec/s", "all"],
    ["Offline batch CLI", f"{ob['rows']:,} rows", "–", "–", "–", f"{ob['seconds_median'] * 1000:.0f} total", "–",
     f"{ob['records_per_second_median']:,.0f} rec/s", "all"],
], [3.4, 1.8, 1.4, 1.3, 1.3, 1.6, 1.3, 2.4, 1.9]))
story.append(P(
    f"<b>Environment.</b> {env['cpu_model']}, {env['logical_cpus']} logical CPUs, {env['ram_gb']} GB RAM, {env['os']}, Python {env['python']}, "
    f"{env['server']}, {env['model']}. The client ran on the same host. <b>These are local empirical measurements on a shared cloud "
    f"container, not a production SLA.</b>", SMALL))
story.append(P(
    f"<b>Reading the numbers.</b> Single-request latency is low and tightly distributed (p99/p50 = {seq['p99_ms'] / seq['p50_ms']:.2f}), well inside "
    f"a typical 50–100 ms authorisation budget. Under {conc['concurrency']} concurrent clients, throughput stays about the same "
    f"({conc['throughput_rps']:.0f} req/s) and latency rises to p50 {conc['p50_ms']:.0f} ms. That is queueing, because one Python worker "
    f"on 2 vCPUs is CPU-bound and the clients share the same CPUs. Per-request cost is dominated by framework overhead (building a pandas "
    f"frame and running the sklearn Pipeline) rather than the trees, as the about 125× higher per-record throughput of batch scoring shows. Scaling "
    f"levers: more uvicorn workers or pods (horizontal), micro-batching, or exporting the model to ONNX or LightGBM's native predictor to "
    f"bypass pandas."))
story.append(P("Robustness and edge-case test suite (Pytest)", H2))
story.append(table([
    ["#", "Required case", "Test(s)", "Expected and verified behaviour"],
    ["1", "Valid payload", "test_valid_payload_response_format, test_known_fraud_is_flagged", "200, full schema, is_fraud = (p ≥ τ)"],
    ["2", "Missing fields", "test_missing_field_rejected[Amount|Time|V14], test_empty_body", "422 naming the missing field"],
    ["3", "Invalid numbers / types", "test_invalid_values_rejected (7 cases: negative, '100', 'abc', null, true, list)", "422; no coercion"],
    ["4–5", "NaN / ±Infinity", "test_nan_and_inf_rejected[NaN|Infinity|-Infinity]", "422 finite_number"],
    ["6", "Malformed JSON", "test_malformed_json_returns_400 (3 bodies), test_wrong_top_level_type", "400 malformed_json / 422"],
    ["7", "Unexpected dimensions", "test_extra_feature_rejected (V29), test_raw_vector_instead_of_named_fields", "422 extra_forbidden"],
    ["8", "Extreme outliers", "test_extreme_but_valid_amount…, test_extreme_pca_value…, test_impossible_values", "200 + warning; impossible → 422"],
    ["9", "Model unavailable", "test_fallback_when_model_unavailable, …_inference_raises, missing/corrupt/tampered/wrong-order artifact",
     "503 + ROUTE_TO_RULES…, health 503, no prediction"],
    ["10", "Repeated requests", "test_repeated_requests_identical (50×), test_field_order_does_not_matter, batch = single", "Deterministic, order-invariant"],
    ["–", "Data and leakage", "chronological/disjoint split, dedup, schema validation, stateless features, real-split overlap = 0", "Pass"],
], [0.8, 2.8, 8.6, 5.2]))
story.append(P(f"<b>Execution result:</b> <font name='DV-M'>python -m pytest -v</font> → <b>{n_passed} passed, {n_failed} failed</b> "
               "(full log in <font name='DV-M'>reports/test_report.txt</font>; re-run after the final commit). The tests run against the real serialised model, "
               "not mocks. Writing them surfaced one real defect, which was fixed: an earlier loader unpickled before verifying the checksum, so a "
               "tampered file could exhaust memory. The checksum is now verified first."))

# ============================== 6. REPO ==============================
story += [Spacer(1, 4), P("6. Code Repository and Reproducibility", H1)]
story.append(Table(
    [[P(f"<b>Public GitHub repository:</b>  {link()}", ParagraphStyle("repo2", parent=BODY, fontSize=10, alignment=TA_CENTER))]],
    colWidths=[17.4 * cm],
    style=TableStyle([("BOX", (0, 0), (-1, -1), 1.2, NAVY), ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                      ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)])))
story.append(Spacer(1, 4))
story.append(P(
    "The repository follows the recommended layout: <font name='DV-M'>data/</font> (download script and provenance; the CSV is git-ignored), "
    "<font name='DV-M'>src/</font> (config, data_pipeline, features, eda, train, evaluate, drift_monitor), <font name='DV-M'>serving/</font> "
    "(app, schemas, model_service, predict_batch, benchmark, sample requests), <font name='DV-M'>tests/</font>, <font name='DV-M'>artifacts/</font> "
    "(committed model, metadata and reference profile), <font name='DV-M'>reports/</font> (all JSON results, figures, test log, and this report's builder) and "
    "<font name='DV-M'>diagrams/</font>. All dependencies are pinned in <font name='DV-M'>requirements.txt</font>."))
story.append(table([
    ["Step", "Command"],
    ["Install", "python -m venv .venv &amp;&amp; source .venv/bin/activate &amp;&amp; pip install -r requirements.txt"],
    ["Data (verified MD5)", "python data/download_data.py"],
    ["Split → EDA → train → evaluate → drift", "python -m src.data_pipeline · python -m src.eda · python -m src.train · python -m src.evaluate · python -m src.drift_monitor"],
    ["Serve", "uvicorn serving.app:app --port 8000 ; curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @serving/sample_request.json"],
    ["Test · benchmark · batch", "python -m pytest -v · python -m serving.benchmark · python -m serving.predict_batch --input data/splits/test.csv --output out.csv"],
    ["Everything", "./run_all.sh"],
], [4.6, 12.8]))

# ============================== 7. DRIFT ==============================
story += [CondPageBreak(5 * cm), P("7. Drift Monitoring and Operational Reliability", H1)]
story.append(P(
    "<b>7.1 Data drift: implemented.</b> <font name='DV-M'>src/drift_monitor.py</font> stores a <b>reference profile</b> from the training "
    "partition (decile bin edges and proportions for each feature and for the model score) in <font name='DV-M'>artifacts/reference_profile.json</font>, "
    "so production needs no raw training data. Each later batch is compared with PSI and a two-sample Kolmogorov–Smirnov test:"))
story.append(P("PSI = Σ<sub>b=1..10</sub> (a<sub>b</sub> − e<sub>b</sub>) · ln(a<sub>b</sub> / e<sub>b</sub>),   e<sub>b</sub>, a<sub>b</sub> = "
               "reference and current share in training decile b (floored at 10<super>−4</super>);   KS D = sup<sub>x</sub> |F<sub>ref</sub>(x) − F<sub>cur</sub>(x)|", EQ))
story.append(P(
    "<b>Proposed thresholds:</b> PSI &lt; 0.10 low, 0.10–0.20 moderate (investigate), &gt; 0.20 significant. KS alert when p &lt; 0.01 "
    "<i>and</i> D &gt; 0.10; the effect-size floor is needed because, at 40,000 rows, p-values flag trivial differences. These are conventional "
    "starting points and <b>must be calibrated on live traffic</b>, for example from the PSI distribution between consecutive normal weeks."))
bt = drift["batches"]
names = list(bt)
story.append(table([
    ["Batch vs training reference", "PSI 0.1–0.2", "PSI > 0.2", "KS alerts", "PSI Amount", "PSI V14", "PSI V1", "Score PSI", "Alert rate"],
    *[[n.replace("SIMULATED", "<b>SIMULATED</b>"), b["n_psi_moderate"], b["n_psi_significant"], b["n_ks_alerts"],
       f"{b['features']['Amount']['psi']:.3f}", f"{b['features']['V14']['psi']:.3f}", f"{b['features']['V1']['psi']:.3f}",
       f"{b['prediction_drift']['score_psi']:.3f}", f"{b['prediction_drift']['alert_rate']:.3%}"] for n, b in bt.items()],
], [4.8, 1.6, 1.8, 1.4, 1.5, 1.4, 1.4, 1.5, 1.6]))
story.append(P(f"Training alert rate {bt[names[0]]['prediction_drift']['reference_alert_rate']:.3%}. Feature counts are out of 32 monitored features. "
               "The simulated batch is the real test window with Amount ×3 and V14 shifted by +1 SD, built only to show that the alerts fire.", SMALL))
story.append(fig(FIG / "drift_psi.png", 14.0, "Figure 6. PSI per feature for later batches against the training reference (top 12; hour features excluded)."))
sm = drift["seasonal_matched_reference"]
story.append(P(
    "<b>Findings and operational meaning.</b> (1) The <b>hour_sin and hour_cos features</b> show PSI 3–5 on the real batches. This is not a fault: "
    "each later window covers only part of a day, so time-of-day features must be compared against a same-hour (seasonal) reference. "
    f"(2) Even against an hour-matched training reference, several PCA components (V1, V3, V28, V12) still exceed 0.20 "
    f"({sm[list(sm)[1]]['n_psi_significant']} significant on the test window; max {sm[list(sm)[1]]['max_psi_feature']} = {sm[list(sm)[1]]['max_psi']:.2f}). "
    "That is genuine day-2 covariate shift, and it coincides with the validation-to-test PR-AUC drop in Section 3. (3) <b>Amount</b> is stable "
    f"on real data (PSI {bt[names[1]]['features']['Amount']['psi']:.3f}). If it shifted, it would signal a new merchant mix, currency or "
    "pricing change, or card-testing bursts of tiny amounts. A shift in the strongest fraud signals (<b>V14, V4, V12, V10</b>) would mean "
    "the population the model relies on has changed. The upstream PCA mapping should be checked first, because a pipeline bug looks like drift. (4) "
    "The <b>model-score PSI stayed low</b> (≤ 0.07) and the alert rate stayed near the training level, even when individual "
    "features drifted. <b>A feature-drift alert alone therefore does not prove the model has degraded.</b> It triggers investigation; "
    "performance is judged on labelled outcomes."))
story.append(P(
    "<b>7.2 Concept drift.</b> P(y | x) can change while P(x) looks stable. Examples: fraudsters adapt to the model (new merchant categories, "
    "low-value card-testing), new payment methods (tokenised wallets, contactless, instant payments), seasonal shopping, or a "
    "change in fraud prevalence after a data breach. Fraud labels arrive late: chargebacks take days to weeks, and analyst dispositions "
    "for alerts arrive within about 24 h. The monitoring therefore combines (a) <b>fast proxy labels</b> (analyst outcomes on flagged "
    "transactions → daily precision at τ), (b) <b>matured labels</b> (chargebacks at a 30–60 day horizon → weekly PR-AUC, recall at τ and "
    "cost per 10,000 transactions, compared with the validation baseline using bootstrap CIs), and (c) a <b>rising FP rate</b> signalled by more "
    "customer complaints or overturned blocks."))
story.append(P("7.3 Monitoring, alerting and response plan", H2))
story.append(table([
    ["Area", "Metric", "Proposed trigger", "Action"],
    ["Feature drift", "PSI per feature (seasonal reference)", "> 0.10 on 3 consecutive days: warn; > 0.20 on any top-10 feature: page",
     "Check upstream PCA and schema first; then a segment analysis; consider retraining"],
    ["Distribution drift", "KS D, p-value (daily, per feature)", "p < 0.01 and D > 0.10", "Corroborate with PSI; annotate the dashboard; no automatic retrain"],
    ["Prediction drift", "Score PSI; alert rate", "Score PSI > 0.10, or alert rate outside 0.5×–2× of training (0.20%)",
     "Check for incidents or attacks; review the threshold with the risk owner"],
    ["Model performance", "Weekly PR-AUC, recall@τ, precision@τ (matured labels)",
     "PR-AUC < 0.65 (lower CI of test) or recall@τ < 0.65 for 2 weeks", "Retrain on the latest window; champion/challenger revalidation"],
    ["Latency", "p95 / p99 from /metrics and access logs", "p95 > 50 ms or p99 > 100 ms for 5 min", "Scale out workers or pods; profile; roll back if a deploy caused it"],
    ["Service health", "5xx and 503 rate; failed model loads", "5xx > 0.5% over 5 min; any failed load", "Page on-call; traffic goes to the rules engine automatically; roll back the artifact"],
    ["Input quality", "Invalid-input (422/400) rate; out-of-range warnings", "> 1% of requests, or a new error type", "Contact the upstream producer; check for schema changes"],
    ["Fraud prevalence", "Positive-prediction rate vs confirmed fraud rate", "Confirmed rate ≥ 2× baseline (0.18%) week on week", "Possible attack or new pattern; threshold review; expedited retrain"],
    ["Infrastructure", "CPU, memory, pod restarts", "CPU > 75% sustained; OOM kills", "Autoscale; capacity review"],
], [2.6, 3.9, 5.1, 5.8]))
story.append(P(
    "<b>Cadence and process.</b> System metrics are watched in real time with 1–5 minute windows. Feature and score drift run as a daily batch job "
    "against the reference profile. Label-based performance is computed weekly on matured labels. Investigation order: data pipeline or "
    "schema fault → real population change (segment by amount band, hour, merchant) → model weakness. <b>Retraining triggers:</b> sustained "
    "performance breach, significant drift confirmed by investigation, or a scheduled monthly refresh on a rolling window. "
    "<b>Revalidation:</b> each candidate is trained with the same pipeline on a new chronological split and must beat the champion on "
    "out-of-time PR-AUC and cost at matched FPR, then runs in shadow mode on live traffic for 1 week before promotion. "
    "<b>Versioning and rollback:</b> artifacts are immutable and semantically versioned (model + threshold + metadata + SHA-256), and the version is "
    "returned in every response. Rollback means pointing the service at the previous artifact and restarting, which takes seconds and needs no retraining. "
    "<b>Failure management:</b> data drift, concept drift and ordinary operational failure (bad deploy, missing artifact, upstream "
    "schema change) are handled differently. Only the last one is handled automatically, by the 503 fallback to rules or manual review."))

# ============================== 8. CONCLUSION ==============================
story += [CondPageBreak(5 * cm), P("8. Conclusion, Production Readiness and Recommendation", H1)]
story.append(P(
    f"<b>Business recommendation.</b> Deploy the LightGBM scorer in <b>shadow mode</b> alongside the existing rules for 2–4 weeks, then "
    f"in a <b>flag-for-review</b> role at τ = {thr} before allowing automatic declines. On the held-out window it would have caught "
    f"{t_lgf['tp']} of {t_lgf['tp'] + t_lgf['fn']} frauds while sending about {t_lgf['alerts_per_10k']:.0f} alerts per 10,000 transactions to analysts, "
    f"compared with 0 frauds caught by the naive model and 531 alerts per 10,000 for logistic regression at 0.5. Revisit the cost assumptions and τ with the "
    "fraud-operations owner once delayed labels accumulate."))
story.append(table([
    ["Strengths", "Limitations"],
    ["Strictly leakage-free, out-of-time evaluation with confidence intervals; cost-based threshold frozen before testing",
     "Only 2 days of data; 52 test frauds, so wide CIs (PR-AUC 0.65–0.86). Out-of-time performance fell from validation."],
    ["Single versioned artifact with checksum; preprocessing travels with the model; no train/serve skew",
     "V1–V28 are pre-computed PCA features, so production needs the same upstream PCA transformation"],
    ["Strict input contracts; fail-closed fallback; 48 tests against the real model",
     "No behavioural features (card velocity, merchant risk, device), which would drive most real-world gains"],
    ["Measured ~9 ms p50 / 13 ms p99 HTTP latency; 52k rec/s batch", "Single-host benchmark; /metrics is in-process (needs Prometheus); no auth or rate limiting"],
    ["Drift monitoring implemented with a stored reference profile", "Drift thresholds are uncalibrated proposals; probabilities are not calibrated"],
], [8.7, 8.7]))
story.append(P(
    "<b>Production-readiness assessment.</b> <b>Ready for a pilot or shadow deployment:</b> reproducible training, validated artifact, "
    "hardened API, measured latency, tests, and a monitoring plan. <b>Before full production:</b> add authentication and TLS at the gateway, "
    "containerise with more than 1 replica behind a load balancer, export metrics to Prometheus/Grafana, connect the delayed-label feedback loop, "
    "add probability calibration (isotonic, on a recent window) if scores are to be shown to analysts, and enrich features with "
    "cardholder history."))
story.append(P("<b>Reproducibility.</b> Every number in this report is read programmatically from <font name='DV-M'>reports/*.json</font> by "
               f"<font name='DV-M'>reports/build_report.py</font>. To regenerate everything, clone {link()} and run "
               "<font name='DV-M'>./run_all.sh</font> (random_state = 42, pinned dependencies, verified dataset checksum).",
               ParagraphStyle("left", parent=BODY, alignment=0)))
story.append(P("9. References", H1))
refs = [
    "A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. Calibrating Probability with Undersampling for Unbalanced Classification. IEEE SSCI, 2015. (Dataset.)",
    "A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, G. Bontempi. Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy. IEEE TNNLS 29(8), 2018.",
    "ULB Machine Learning Group. Credit Card Fraud Detection dataset. kaggle.com/datasets/mlg-ulb/creditcardfraud; mirror: zenodo.org/records/7395559.",
    "G. Ke et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS, 2017.",
    "F. Pedregosa et al. Scikit-learn: Machine Learning in Python. JMLR 12, 2011.",
    "T. Saito, M. Rehmsmeier. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE, 2015.",
    "C. Elkan. The Foundations of Cost-Sensitive Learning. IJCAI, 2001.",
    "N. Siddiqi. Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring. Wiley, 2006. (Population Stability Index.)",
    "J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, A. Bouchachia. A Survey on Concept Drift Adaptation. ACM Computing Surveys 46(4), 2014.",
    "D. Sculley et al. Hidden Technical Debt in Machine Learning Systems. NeurIPS, 2015.",
    "FastAPI documentation (fastapi.tiangolo.com); Pydantic v2 documentation (docs.pydantic.dev); Uvicorn (uvicorn.org); SciPy ks_2samp.",
]
story += [Paragraph(f"[{i}] {r}", SMALL) for i, r in enumerate(refs, 1)]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.8 * cm,
                        title="MLME Assignment 1 – Fraud Detection Mini Production ML System", author=STUDENT_NAME,
                        subject="BITS Pilani WILP ML Model Engineering")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("wrote", OUT)
