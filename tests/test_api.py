"""API contract, robustness and fallback tests (run against the real serialized model)."""
import json
import math

import pytest

import serving.app as app_module
from src.config import RAW_INPUT_FEATURES


def post_raw(client, body: str):
    return client.post("/predict", content=body, headers={"content-type": "application/json"})


# 1. valid payload ------------------------------------------------------------
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_version"] == "1.0.0"


def test_valid_payload_response_format(client, valid_payload):
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200, r.text
    b = r.json()
    assert set(b) >= {"prediction", "is_fraud", "fraud_probability", "decision_threshold", "model_version", "risk_band"}
    assert b["prediction"] in {"fraudulent", "legitimate"}
    assert 0.0 <= b["fraud_probability"] <= 1.0
    assert b["is_fraud"] == (b["fraud_probability"] >= b["decision_threshold"])
    assert b["transaction_id"] == "t-legit"
    assert r.headers.get("X-Request-ID")


def test_known_fraud_is_flagged(client, fraud_payload):
    b = client.post("/predict", json=fraud_payload).json()
    assert b["fraud_probability"] > b["decision_threshold"]


# 2. missing fields -----------------------------------------------------------
@pytest.mark.parametrize("field", ["Amount", "Time", "V14"])
def test_missing_field_rejected(client, valid_payload, field):
    valid_payload.pop(field)
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_input"
    assert any(field in e["loc"] for e in r.json()["detail"])


def test_empty_body_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


# 3. invalid numeric values / types --------------------------------------------
@pytest.mark.parametrize(
    "field,value",
    [("Amount", -10.0), ("Amount", "100"), ("V3", "abc"), ("Time", -1.0), ("V1", None), ("V2", True), ("V5", [1.0])],
)
def test_invalid_values_rejected(client, valid_payload, field, value):
    valid_payload[field] = value
    assert client.post("/predict", json=valid_payload).status_code == 422


# 4 & 5. NaN and infinity (Python's json allows these non-standard literals) -----
@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_inf_rejected(client, valid_payload, literal):
    body = json.dumps(valid_payload).replace(f'"V7": {valid_payload["V7"]}', f'"V7": {literal}')
    assert literal in body
    r = post_raw(client, body)
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "finite_number"


# 6. malformed JSON --------------------------------------------------------------
@pytest.mark.parametrize("body", ['{"Time": 1, "Amount": ', "not json", '[1,2,3'])
def test_malformed_json_returns_400(client, body):
    r = post_raw(client, body)
    assert r.status_code in (400, 422)
    if r.status_code == 400:
        assert r.json()["error"] == "malformed_json"


def test_wrong_top_level_type(client):
    assert post_raw(client, "[1, 2, 3]").status_code == 422


# 7. unexpected feature dimensions ------------------------------------------------
def test_extra_feature_rejected(client, valid_payload):
    valid_payload["V29"] = 0.5
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "extra_forbidden"


def test_raw_vector_instead_of_named_fields_rejected(client):
    assert client.post("/predict", json={"features": [0.0] * 31}).status_code == 422


# 8. extreme outliers: possible-but-rare values are scored with a warning, impossible ones rejected
def test_extreme_but_valid_amount_scored_with_warning(client, valid_payload):
    valid_payload["Amount"] = 250_000.0
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200
    assert any("exceeds training max" in w for w in r.json()["warnings"])


def test_extreme_pca_value_scored_with_warning(client, valid_payload):
    valid_payload["V4"] = 400.0
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200
    assert math.isfinite(r.json()["fraud_probability"])
    assert r.json()["warnings"]


def test_impossible_values_rejected(client, valid_payload):
    valid_payload["Amount"] = 1e12
    assert client.post("/predict", json=valid_payload).status_code == 422
    valid_payload["Amount"], valid_payload["V1"] = 10.0, 1e9
    assert client.post("/predict", json=valid_payload).status_code == 422


# 10. repeated requests are deterministic and stable ------------------------------
def test_repeated_requests_identical(client, valid_payload):
    probs = {client.post("/predict", json=valid_payload).json()["fraud_probability"] for _ in range(50)}
    assert len(probs) == 1


def test_field_order_does_not_matter(client, valid_payload):
    reordered = dict(reversed(list(valid_payload.items())))
    a = client.post("/predict", json=valid_payload).json()["fraud_probability"]
    b = client.post("/predict", json=reordered).json()["fraud_probability"]
    assert a == b


def test_batch_endpoint_matches_single(client, valid_payload, fraud_payload):
    r = client.post("/predict/batch", json={"transactions": [valid_payload, fraud_payload]})
    assert r.status_code == 200
    b = r.json()
    assert b["n"] == 2
    single = client.post("/predict", json=fraud_payload).json()["fraud_probability"]
    assert b["predictions"][1]["fraud_probability"] == single


def test_batch_limits(client, valid_payload):
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422
    assert client.post("/predict/batch", json={"transactions": [valid_payload] * 1001}).status_code == 422


def test_metrics_endpoint(client):
    m = client.get("/metrics").json()
    assert m["counts"]["requests"] > 0 and m["counts"]["invalid_input"] > 0
    assert set(m["latency_ms"]) == {"p50", "p95", "p99"}


# 9. model unavailable -> explicit 503 + fallback routing, never "legitimate" ------
def test_fallback_when_model_unavailable(client, valid_payload):
    svc = app_module.service
    saved = svc.pipeline, svc.load_error
    try:
        svc.pipeline, svc.load_error = None, "FileNotFoundError: simulated"
        h = client.get("/health")
        assert h.status_code == 503 and h.json()["status"] == "degraded"
        r = client.post("/predict", json=valid_payload)
        assert r.status_code == 503
        body = r.json()
        assert body["error"] == "model_unavailable"
        assert body["fallback_action"] == "ROUTE_TO_RULES_ENGINE_OR_MANUAL_REVIEW"
        assert "prediction" not in body  # never silently approves
        assert r.headers.get("Retry-After")
    finally:
        svc.pipeline, svc.load_error = saved
    assert client.get("/health").status_code == 200


def test_fallback_when_inference_raises(client, valid_payload):
    svc = app_module.service

    class Broken:
        def predict_proba(self, X):
            raise MemoryError("simulated OOM")

    saved = svc.pipeline
    try:
        svc.pipeline = Broken()
        r = client.post("/predict", json=valid_payload)
        assert r.status_code == 503 and r.json()["fallback_action"]
    finally:
        svc.pipeline = saved


def test_input_contract_matches_model(client):
    schema = client.get("/openapi.json").json()["components"]["schemas"]["Transaction"]
    assert set(RAW_INPUT_FEATURES) <= set(schema["required"])
