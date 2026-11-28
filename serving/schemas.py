"""Pydantic request/response contracts for the fraud-scoring API."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

# Hard validity limits. These reject *impossible* values, not merely unusual ones:
# genuine extreme-but-possible transactions are scored and flagged with a warning instead.
MAX_AMOUNT = 1_000_000.0          # larger than any plausible single card transaction
MAX_ABS_PCA = 1_000.0             # PCA components in the data reach |~120|; 1000 means corrupt input
MAX_TIME_SECONDS = 10 * 365 * 86_400  # offset from reference epoch; >10 years is a bug upstream

_STRICT = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

_pca_fields = {
    f"V{i}": (float, Field(..., ge=-MAX_ABS_PCA, le=MAX_ABS_PCA, description=f"PCA component {i}"))
    for i in range(1, 29)
}

_TransactionBase = create_model(  # type: ignore[call-overload]
    "_TransactionBase",
    __config__=_STRICT,
    transaction_id=(Optional[str], Field(None, max_length=64, description="Caller's record id, echoed back")),
    Time=(float, Field(..., ge=0, le=MAX_TIME_SECONDS, description="Seconds since reference start")),
    Amount=(float, Field(..., ge=0, le=MAX_AMOUNT, description="Transaction amount (EUR)")),
    **_pca_fields,
)


class Transaction(_TransactionBase):  # type: ignore[misc, valid-type]
    """One card transaction. Exactly Time, Amount, V1..V28 (+ optional transaction_id).

    Unknown fields are rejected (extra='forbid'), NaN/Infinity are rejected
    (allow_inf_nan=False), and strings are not coerced to numbers (strict=True).
    """

    model_config = _STRICT


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    transaction_id: Optional[str]
    prediction: Literal["fraudulent", "legitimate"]
    is_fraud: bool
    fraud_probability: float
    decision_threshold: float
    risk_band: Literal["low", "medium", "high"]
    model_name: str
    model_version: str
    warnings: list[str] = []


class BatchResponse(BaseModel):
    model_version: str
    decision_threshold: float
    n: int
    n_flagged: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: Optional[str]
    model_version: Optional[str]
    decision_threshold: Optional[float]
    uptime_seconds: float
    detail: Optional[str] = None


class ErrorResponse(BaseModel):
    error: str
    detail: object
    request_id: Optional[str] = None
    fallback_action: Optional[str] = None
