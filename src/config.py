"""Central configuration for the fraud-detection mini production ML system.

Every path, seed, split fraction and business-cost assumption lives here so that
training, evaluation, serving and monitoring all read the same values.
"""
from __future__ import annotations

from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "creditcard.csv"
SPLIT_DIR = DATA_DIR / "splits"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "serialized_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
REFERENCE_PROFILE_PATH = ARTIFACT_DIR / "reference_profile.json"
REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

# ----------------------------------------------------------------------------
# Dataset provenance
# ----------------------------------------------------------------------------
DATASET_NAME = "Credit Card Fraud Detection (ULB Machine Learning Group / Worldline)"
DATASET_PRIMARY_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
# Mirrors tried in order by data/download_data.py (no credentials needed).
DATASET_MIRRORS = [
    # Public Zenodo deposit of the original CSV (md5 published on the record page).
    "https://zenodo.org/records/7395559/files/creditcard.csv?download=1",
    # TensorFlow tutorial mirror of the original CSV.
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
    # University course repository containing the original Kaggle CSV, zipped.
    "https://raw.githubusercontent.com/stat432/credit-analysis/master/data-raw/creditcard.csv.zip",
]
DATASET_MD5 = "e90efcb83d69faf99fcab8b0255024de"
EXPECTED_ROWS = 284_807
EXPECTED_FRAUD = 492

# ----------------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------------
TARGET = "Class"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_INPUT_FEATURES = ["Time", *PCA_FEATURES, "Amount"]  # fields accepted at inference
# Model feature order produced by src.features.engineer_features
MODEL_FEATURES = [*PCA_FEATURES, "log_amount", "hour_sin", "hour_cos"]

# ----------------------------------------------------------------------------
# Splitting (chronological: train = earliest 70 %, validation = next 15 %, test = last 15 %)
# ----------------------------------------------------------------------------
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# Business cost assumptions used for threshold selection (validation set only)
# ----------------------------------------------------------------------------
# A missed fraud (FN) costs the issuer the chargeback plus handling. The dataset's mean
# fraudulent amount is ~122 EUR; we round the all-in cost of a missed fraud to 100 units.
# A false alert (FP) costs an analyst review / customer friction, set to 5 units.
COST_FALSE_NEGATIVE = 100.0
COST_FALSE_POSITIVE = 5.0
# Operational constraint: alerts must keep the false-positive rate at or below 0.1 %
# so the manual-review queue stays manageable.
MAX_FALSE_POSITIVE_RATE = 0.001

# ----------------------------------------------------------------------------
# Model versioning
# ----------------------------------------------------------------------------
MODEL_NAME = "fraud-lgbm"
MODEL_VERSION = "1.0.0"

# ----------------------------------------------------------------------------
# Drift thresholds (provisional; to be calibrated on live traffic)
# ----------------------------------------------------------------------------
PSI_LOW = 0.10
PSI_HIGH = 0.20
KS_PVALUE_ALERT = 0.01
KS_STAT_ALERT = 0.10
