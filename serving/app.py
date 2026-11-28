"""FastAPI fraud-scoring service.

Start:  uvicorn serving.app:app --host 127.0.0.1 --port 8000

Endpoints
* GET  /health          liveness + model status (503 when degraded)
* POST /predict         score one transaction
* POST /predict/batch   score up to 1000 transactions
* GET  /metrics         rolling operational counters for monitoring

Fallback policy: if the model cannot score, the API NEVER answers "legitimate". It returns
HTTP 503 with fallback_action=ROUTE_TO_RULES_ENGINE_OR_MANUAL_REVIEW so the payment switch
applies its existing rules / manual-review path.
"""
from __future__ import annotations

import collections
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.model_service import ModelService, ModelUnavailableError
from serving.schemas import (
    BatchRequest,
    BatchResponse,
    ErrorResponse,
    HealthResponse,
    PredictionResponse,
    Transaction,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("serving.api")

FALLBACK_ACTION = "ROUTE_TO_RULES_ENGINE_OR_MANUAL_REVIEW"
STARTED = time.time()


class Metrics:
    """In-process counters; in production these would be exported to Prometheus."""

    def __init__(self, window: int = 5000):
        self.counts = collections.Counter()
        self.latencies = collections.deque(maxlen=window)
        self.scores = collections.deque(maxlen=window)

    def snapshot(self) -> dict:
        lat = np.array(self.latencies) if self.latencies else np.array([0.0])
        sc = np.array(self.scores) if self.scores else np.array([0.0])
        total = max(self.counts["requests"], 1)
        return {
            "counts": dict(self.counts),
            "error_rate": self.counts["errors_5xx"] / total,
            "invalid_input_rate": self.counts["invalid_input"] / total,
            "fraud_alert_rate": self.counts["fraud_alerts"] / max(self.counts["scored"], 1),
            "latency_ms": {q: float(np.percentile(lat, int(q[1:]))) for q in ("p50", "p95", "p99")},
            "score_mean": float(sc.mean()),
            "score_p99": float(np.percentile(sc, 99)),
        }


service = ModelService()
metrics = Metrics()


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.load()  # load once at startup; never retrain inside the API
    if not service.loaded:
        metrics.counts["failed_model_loads"] += 1
    yield


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    request.state.request_id = rid
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-ms"] = f"{ms:.3f}"
    if request.url.path.startswith("/predict"):
        metrics.counts["requests"] += 1
        metrics.latencies.append(ms)
        if response.status_code >= 500:
            metrics.counts["errors_5xx"] += 1
    return response


# ------------------------------------------------------------------ error handlers
@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    malformed = any(e.get("type") == "json_invalid" for e in errors)
    metrics.counts["invalid_input"] += 1
    detail = [
        {"loc": [str(x) for x in e.get("loc", [])], "type": e.get("type"), "msg": e.get("msg")} for e in errors
    ]
    status = 400 if malformed else 422
    log.warning(json.dumps({"event": "rejected_input", "request_id": request.state.request_id, "status": status,
                            "errors": detail[:5]}))
    body = ErrorResponse(error="malformed_json" if malformed else "invalid_input", detail=detail,
                         request_id=request.state.request_id)
    return JSONResponse(status_code=status, content=body.model_dump())


@app.exception_handler(ModelUnavailableError)
async def model_unavailable_handler(request: Request, exc: ModelUnavailableError):
    metrics.counts["model_unavailable"] += 1
    log.error(json.dumps({"event": "scoring_failed", "request_id": request.state.request_id, "error": str(exc)}))
    body = ErrorResponse(error="model_unavailable", detail=str(exc), request_id=request.state.request_id,
                         fallback_action=FALLBACK_ACTION)
    return JSONResponse(status_code=503, content=body.model_dump(), headers={"Retry-After": "5"})


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    log.exception("unhandled error")
    body = ErrorResponse(error="internal_error", detail=type(exc).__name__,
                         request_id=getattr(request.state, "request_id", None), fallback_action=FALLBACK_ACTION)
    return JSONResponse(status_code=500, content=body.model_dump())


# ------------------------------------------------------------------ endpoints
@app.get("/health", response_model=HealthResponse)
def health():
    body = HealthResponse(
        status="ok" if service.loaded else "degraded",
        model_loaded=service.loaded,
        model_name=service.name,
        model_version=service.version,
        decision_threshold=service.threshold,
        uptime_seconds=round(time.time() - STARTED, 1),
        detail=service.load_error,
    )
    return JSONResponse(status_code=200 if service.loaded else 503, content=body.model_dump())


def _respond(records: list[dict], ids: list, probs: np.ndarray) -> list[PredictionResponse]:
    out = []
    for rec, tid, p in zip(records, ids, probs):
        flag = bool(p >= service.threshold)
        warnings = service.range_warnings(rec)
        metrics.counts["scored"] += 1
        metrics.counts["fraud_alerts"] += int(flag)
        metrics.counts["out_of_range_warnings"] += int(bool(warnings))
        metrics.scores.append(float(p))
        out.append(
            PredictionResponse(
                transaction_id=tid,
                prediction="fraudulent" if flag else "legitimate",
                is_fraud=flag,
                fraud_probability=round(float(p), 6),
                decision_threshold=service.threshold,
                risk_band=service.risk_band(float(p)),
                model_name=service.name,
                model_version=service.version,
                warnings=warnings,
            )
        )
    return out


@app.post("/predict", response_model=PredictionResponse, responses={422: {"model": ErrorResponse},
                                                                     503: {"model": ErrorResponse}})
def predict(txn: Transaction, request: Request):
    rec = txn.model_dump(exclude={"transaction_id"})
    p = service.predict_proba([rec])
    resp = _respond([rec], [txn.transaction_id], p)[0]
    log.info(json.dumps({"event": "scored", "request_id": request.state.request_id, "txn": txn.transaction_id,
                         "p": resp.fraud_probability, "flag": resp.is_fraud}))
    return resp


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    recs = [t.model_dump(exclude={"transaction_id"}) for t in batch.transactions]
    probs = service.predict_proba(recs)  # one vectorised call
    preds = _respond(recs, [t.transaction_id for t in batch.transactions], probs)
    return BatchResponse(model_version=service.version, decision_threshold=service.threshold, n=len(preds),
                         n_flagged=sum(p.is_fraud for p in preds), predictions=preds)


@app.get("/metrics")
def get_metrics():
    return metrics.snapshot()
