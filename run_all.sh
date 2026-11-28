#!/usr/bin/env bash
# End-to-end reproduction: data -> EDA -> train -> evaluate -> drift -> tests -> benchmark.
set -euo pipefail
cd "$(dirname "$0")"
python data/download_data.py
python -m src.data_pipeline
python -m src.eda
python -m src.train
python -m src.evaluate
python -m src.drift_monitor
python -m pytest -v | tee reports/test_report.txt
python -m serving.benchmark
