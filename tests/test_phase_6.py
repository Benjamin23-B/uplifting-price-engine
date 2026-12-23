"""Phase 6 gate: API schemas, serving, metrics, audit logs, and latency."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import create_app, flush_audit_log
from src.policy.guardrails import deterministic_holdout


def _features() -> dict[str, float]:
    """Return a valid 15-feature request mapping."""
    return {f"x{i}": 0.1 for i in range(15)}


def _find_user(want_holdout: bool, fraction: float = 0.10) -> str:
    """Find a deterministic user id in/out of the holdout bucket."""
    for i in range(10000):
        uid = f"phase6_user_{i}"
        if deterministic_holdout(uid, fraction) == want_holdout:
            return uid
    raise AssertionError("Could not find deterministic holdout user.")


def test_health_model_and_schema_validation(client: TestClient) -> None:
    """Health reports model readiness; malformed payloads are rejected with 422."""
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "ConstantTestModel"

    assert client.post("/predict-offer", json={"features": _features()}).status_code == 422
    assert client.post(
        "/predict-offer", json={"user_id": "u1", "features": {"x0": 1.0}}
    ).status_code == 422
    missing = _features()
    missing.pop("x0")
    assert client.post("/predict-offer", json={"user_id": "u1", "features": missing}).status_code == 422
    extra = _features()
    extra["unexpected"] = 0.0
    assert client.post("/predict-offer", json={"user_id": "u1", "features": extra}).status_code == 422


def test_predict_offer_contract_and_deterministic_holdout(client: TestClient) -> None:
    """Scoring contract is complete and holdout routing is deterministic."""
    holdout_user = _find_user(True)
    active_user = _find_user(False)

    payload_holdout = {"request_id": "req-hold", "user_id": holdout_user, "features": _features()}
    r1 = client.post("/predict-offer", json=payload_holdout)
    r2 = client.post("/predict-offer", json=payload_holdout)
    assert r1.status_code == 200 and r2.status_code == 200
    b1, b2 = r1.json(), r2.json()
    assert b1["request_id"] == "req-hold" and b1["user_id"] == holdout_user
    assert b1["is_holdout"] is True
    assert b1["assigned_arm"] == 0
    assert b1["expected_profit"] == 0.0 and b1["expected_cost"] == 0.0
    assert all(v == 0.0 for v in b1["cate_estimates"].values())
    assert b1["assigned_arm"] == b2["assigned_arm"] and b1["is_holdout"] == b2["is_holdout"]

    active = client.post(
        "/predict-offer",
        json={"request_id": "req-active", "user_id": active_user, "features": _features()},
    )
    assert active.status_code == 200
    body = active.json()
    assert body["is_holdout"] is False
    assert body["assigned_arm"] in (1, 2)
    assert body["expected_profit"] > 0
    assert body["expected_cost"] > 0
    assert set(body["cate_estimates"].keys()) == {"0", "1", "2"}
    assert body["cate_estimates"]["1"] > 0
    assert body["model_version"] == "0.1.0"


def test_metrics_endpoint_and_audit_parquet(api_app, tmp_path: Path) -> None:
    """Metrics counters track requests and audit logs flush to Parquet."""
    with TestClient(api_app) as client:
        for i in range(4):
            response = client.post(
                "/predict-offer",
                json={"user_id": f"metrics_user_{i}", "features": _features()},
            )
            assert response.status_code == 200
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        body = metrics.json()
        assert body["request_count"] == 4
        assert body["audit_log_count"] == 4
        assert body["p95_latency_ms"] >= 0
        assert body["latency_sla_ms"] == 50.0
        assert sum(body["arm_counts"].values()) == 4

    out = flush_audit_log(api_app, tmp_path / "audit.parquet")
    assert out.exists()
    df = pd.read_parquet(out)
    assert len(df) == 4
    assert {
        "request_id",
        "user_id",
        "cate_estimates",
        "assigned_arm",
        "shadow_price",
        "is_holdout",
        "latency_ms",
        "timestamp",
    }.issubset(df.columns)


def test_negative_cate_sleeping_dog_routes_to_control(api_app, api_artifact) -> None:
    """A negative-CATE model must always be served control (treatment 0)."""

    class NegativeModel:
        """Stub model returning negative CATE for every user."""

        def predict_cate(self, X: np.ndarray) -> np.ndarray:
            """Return negative CATE predictions."""
            return np.full(len(X), -0.2, dtype=float)

    artifact = dict(api_artifact)
    artifact["model"] = NegativeModel()
    app = create_app(artifact=artifact)
    with TestClient(app) as client:
        active_user = _find_user(False)
        response = client.post(
            "/predict-offer",
            json={"user_id": active_user, "features": _features()},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["assigned_arm"] == 0
        assert body["expected_profit"] == 0.0
        assert body["expected_cost"] == 0.0


def test_p95_latency_under_50ms_sla(client: TestClient) -> None:
    """Gate 6: p95 response latency stays below the 50ms SLA."""
    for i in range(3):
        assert client.post(
            "/predict-offer", json={"user_id": f"warm_{i}", "features": _features()}
        ).status_code == 200
    timings: list[float] = []
    for i in range(25):
        t0 = time.perf_counter()
        response = client.post(
            "/predict-offer", json={"user_id": f"lat_{i}", "features": _features()}
        )
        timings.append((time.perf_counter() - t0) * 1000.0)
        assert response.status_code == 200
    p95 = float(np.percentile(timings, 95))
    assert p95 < 50.0, f"p95 latency {p95:.2f}ms exceeded 50ms SLA"
