# Mini Production ML System: Real-Time Credit-Card Fraud Scoring

BITS Pilani WILP, ML Model Engineering, Graded Assignment 1 (Option B: Financial Transaction Fraud Detection)
Author: Rodrigues Asiayal Anil Flavy (2025EM1200251)

This is an end-to-end, reproducible ML system. It covers leakage-free data preparation, a cost-sensitive LightGBM fraud model with a threshold chosen on validation data, a FastAPI scoring service with strict schema validation and an explicit fallback, an HTTP latency benchmark, a 48-test Pytest suite, and PSI/KS drift monitoring.

## 1. Objective

The service scores each card transaction **before authorisation completes**. It returns a fraud probability and a decision (`fraudulent` / `legitimate`) at a business-cost-optimised threshold, so that a payment switch can block the transaction or route it to review.

* **Target:** `Class` (1 = fraud, 0 = legitimate)
* **Inputs (available at authorisation time):** `Time`, `Amount`, `V1`…`V28`
* **Serving:** online REST API (FastAPI) plus a batch CLI

## 2. Headline results (all measured, see `reports/`)

| | Value |
|---|---|
| Data | 284,807 transactions, 492 fraud (0.173 %); 283,726 after removing 1,081 exact duplicates |
| Split | chronological 70 / 15 / 15 (train h0–36.9, val h36.9–42.0, test h42.0–48.0) |
| Baseline (majority class) | test accuracy 0.9988, recall **0.00**, PR-AUC 0.001 |
| Baseline (balanced logistic regression) | test PR-AUC 0.688 |
| **Final model (LightGBM, `scale_pos_weight` = 23.3)** | **test PR-AUC 0.762** (95 % bootstrap CI 0.648–0.865), ROC-AUC 0.977 |
| Threshold (frozen on validation) | **0.067** (min cost with FN = 100, FP = 5, validation FPR ≤ 0.1 %) |
| Test @ 0.067 | precision 0.629, recall 0.750, F1 0.684; TP 39, FP 23, FN 13 of 42,559 |
| API latency, 1,000 sequential HTTP requests | **p50 8.7 ms, p95 11.4 ms, p99 13.3 ms**, 112 req/s (1 worker, 2 vCPU) |
| Batch throughput | 14.2k rec/s (HTTP batch endpoint), 52.5k rec/s (offline CLI) |
| Tests | **48 passed** (`reports/test_report.txt`) |

These latency figures are local measurements on a 2-vCPU container, not a production SLA.

## 3. Architecture

![architecture](diagrams/system_architecture.png)

Training and inference are fully decoupled. `src/` builds the artifact once. `serving/` only loads it, verifying its SHA-256 *before* unpickling and running a smoke-test prediction, and never retrains.

## 4. Repository layout

```
├── README.md · requirements.txt · LICENSE · run_all.sh
├── MLME_Assignment_2025EM1200251_Rodrigues_Asiayal_Anil_Flavy.pdf   (technical report)
├── data/
│   ├── README.md              dataset provenance, licence, checksum
│   └── download_data.py       mirror download + MD5/row-count verification
├── src/
│   ├── config.py              paths, seeds, split fractions, cost assumptions, drift thresholds
│   ├── data_pipeline.py       ingestion, schema validation, de-duplication, chronological split
│   ├── features.py            stateless feature engineering (shared by train & serve)
│   ├── eda.py                 exploratory plots + summary
│   ├── train.py               baselines, LightGBM random search, threshold selection, export
│   ├── evaluate.py            test-set metrics, bootstrap CIs, PR/ROC/confusion plots
│   └── drift_monitor.py       PSI + KS against the training reference profile
├── serving/
│   ├── app.py                 FastAPI app: /health /predict /predict/batch /metrics
│   ├── schemas.py             Pydantic request/response contracts
│   ├── model_service.py       artifact loading/validation, scoring, fallback errors
│   ├── predict_batch.py       batch CLI scorer (record IDs preserved)
│   └── benchmark.py           HTTP latency/throughput benchmark
├── tests/                     test_api.py · test_model.py · test_data_pipeline.py
├── artifacts/                 serialized_model.joblib · model_metadata.json · reference_profile.json · baselines.joblib
├── reports/                   *.json results, test_report.txt, figures/, build_report.py
└── diagrams/                  system_architecture.png (+ generator script)
```

## 5. Setup

```bash
git clone https://github.com/Asiayal/bits-mini-production-ml-system.git
cd bits-mini-production-ml-system
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 6. Reproduce everything

```bash
./run_all.sh            # or run the steps below one by one
```

| Step | Command | Output |
|---|---|---|
| Get data | `python data/download_data.py` | `data/creditcard.csv` (verified MD5) |
| Split | `python -m src.data_pipeline` | `data/splits/`, `reports/data_profile.json` |
| EDA | `python -m src.eda` | `reports/figures/eda_*.png` |
| Train | `python -m src.train` (~3 min on 2 CPUs) | `artifacts/*`, `reports/training_results.json` |
| Evaluate | `python -m src.evaluate` | `reports/evaluation_results.json`, figures |
| Drift | `python -m src.drift_monitor` | `reports/drift_report.json`, `artifacts/reference_profile.json` |
| Tests | `python -m pytest -v` | 48 tests |
| Benchmark | `python -m serving.benchmark` | `reports/benchmark_results.json` |

The trained artifacts are committed, so you can start the API and run the tests without retraining. The tests that need `data/splits/` are skipped when those files are absent.

## 7. Run the API

```bash
uvicorn serving.app:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health
```

Two sample payloads taken from real test-window transactions (one fraud, one legitimate) are included:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @serving/sample_request.json
# {"transaction_id":"demo-fraud-001","prediction":"fraudulent","is_fraud":true,"fraud_probability":0.999602,
#  "decision_threshold":0.067,"risk_band":"high","model_name":"fraud-lgbm","model_version":"1.0.0","warnings":[]}

curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @serving/sample_request_legit.json
# {"transaction_id":"demo-legit-001","prediction":"legitimate","is_fraud":false,"fraud_probability":0.0, ...}
```

On Windows PowerShell, use `curl.exe` (not the `curl` alias). Interactive docs are at `http://127.0.0.1:8000/docs`.

| Situation | HTTP status | Body |
|---|---|---|
| Valid | 200 | prediction plus probability, threshold and version |
| Missing field, wrong type, string number, NaN/Infinity, extra field, negative amount | 422 | `{"error":"invalid_input","detail":[...]}` |
| Malformed JSON | 400 | `{"error":"malformed_json",...}` |
| Rare but possible value (e.g. Amount 250,000) | 200 | scored, plus a `warnings` entry (extrapolation) |
| Impossible value (Amount > 1e6, \|V\| > 1000) | 422 | rejected |
| Model missing, corrupt or failing | 503 | `fallback_action: ROUTE_TO_RULES_ENGINE_OR_MANUAL_REVIEW`; never auto-approves |

The batch scorer is a CLI:

```bash
python -m serving.predict_batch --input data/splits/test.csv --output reports/batch_predictions.csv
```

## 8. Leakage safeguards (summary)

1. Exact duplicate rows are removed *before* splitting. Afterwards no feature vector appears in two partitions, which is verified in the tests.
2. The split is a strict time cutoff (past → future). No shuffling, no oversampling and no synthetic data.
3. Imputer and scaler are fitted inside an sklearn `Pipeline` on **train only**. The test checks `scaler.n_samples_seen_ == training_rows`.
4. Raw `Time` (position inside the 48-hour file) is dropped. Only the cyclic hour-of-day is kept.
5. Hyperparameters and the threshold are chosen on **validation**. `src/train.py` never reads the test file, and the test set is scored once in `src/evaluate.py`.
6. `Class` is never an input, and no post-investigation fields exist in the feature set.

## 9. Drift monitoring

`python -m src.drift_monitor` computes PSI (training deciles) and two-sample KS for each feature, plus PSI of the model score and the alert rate, for each later batch. The proposed triggers are PSI < 0.10 low, 0.10–0.20 investigate, > 0.20 significant, and KS p < 0.01 with D > 0.10. These are provisional and must be calibrated on live traffic. On the real later windows, the time-of-day features drift strongly, as expected, because each window covers only part of a day. Several PCA components also shift between day 1 and day 2, while the model-score PSI stays low (0.03–0.07). The full blueprint (concept drift with delayed labels, system SLOs, retraining and rollback) is in the PDF report.

## 10. Known limitations

* Only two days of anonymised (PCA) data exist. Validation and test hold 55 and 52 frauds, so metric CIs are wide.
* Test PR-AUC (0.762) is lower than validation PR-AUC (0.870). This is consistent with day-to-day drift and small-sample noise.
* `V1`–`V28` are pre-computed PCA features, so the API assumes an upstream service produces them with the same PCA basis.
* No cardholder history features (velocity, merchant risk) are present in the public data.
* `/metrics` counters are in-process. Production would export them to Prometheus or Grafana.
* The benchmark ran on a 2-vCPU container with client and server on the same host.

## References

See Section 9 of the PDF report. Main sources: Dal Pozzolo et al. (2015); Ke et al., *LightGBM* (NeurIPS 2017); Pedregosa et al., *Scikit-learn* (JMLR 2011); Saito & Rehmsmeier (2015) on PR curves for imbalanced data; Siddiqi (2006) on PSI; the FastAPI and Pydantic documentation.
