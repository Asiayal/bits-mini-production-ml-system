"""Feature engineering shared by training and inference.

These functions are stateless (no fitted parameters), so applying them before or after
the split cannot leak information. All *fitted* transforms (imputer, scaler) live in the
sklearn Pipeline built in ``src.train`` and are fitted on the training partition only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MODEL_FEATURES, PCA_FEATURES

SECONDS_PER_DAY = 86_400


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw transaction fields to the model's feature space.

    * ``Time`` (seconds since the first transaction of the capture window) is NOT used
      directly: its absolute value only says *when in this 48-hour file* a transaction
      happened and would not generalise to future traffic. We keep only the time of day,
      encoded cyclically so that 23:59 and 00:01 are close.
    * ``Amount`` is heavily right-skewed, so we use ``log1p(Amount)``.
    * ``V1..V28`` are already PCA components and are passed through.
    """
    out = pd.DataFrame(index=df.index)
    for col in PCA_FEATURES:
        out[col] = df[col].astype(float)
    out["log_amount"] = np.log1p(df["Amount"].astype(float).clip(lower=0))
    hour = (df["Time"].astype(float) % SECONDS_PER_DAY) / 3600.0
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    return out[MODEL_FEATURES]


def feature_names_out(transformer=None, input_features=None) -> np.ndarray:
    """Output names for the sklearn FunctionTransformer (module-level so it pickles)."""
    return np.array(MODEL_FEATURES)
