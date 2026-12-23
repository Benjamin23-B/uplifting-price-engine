"""FastAPI integration and latency tests (<50ms SLA)."""

from __future__ import annotations

import time

import numpy as np
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.policy.guardrails import deterministic_holdout


def _features() -> dict[str, float]:
    """Return a valid 15-feature payload."""
    return {f"x{i}": 0.1 for i in range(15)}


def _find_user(want_holdout: bool, fraction: float = 0.10) -> str:
    """Find a deterministic user id inside/outside the holdout bucket."""
    for i in range(10000):
        uid = f"api_user_{i}"
        if deterministic_holdout(uid, fraction) == want_holdout:
            return uid
    raise AssertionError("No deterministic user found.")


def test_health_endpoint(client: TestClient) -> None:
    """Health endpoint reports OK and loaded model metadata."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_score_endpoint_deterministic_holdout_and_contract(client: TestClient) -> None:
    """Predict endpoint returns contract fields and deterministic 10% holdout routing."""
    holdout_user = _find_user(True)
    active_user = _find_user(False)

    holdout_resp = client.post(
        "/predict-offer",
        json={"user_id": holdout_user, "features": _features()},
    )
    assert holdout_resp.status_code == 200
    holdout_body = holdout_resp.json()
    assert holdout_body["is_holdout"] is True
    assert holdout_body["assigned_arm"] == 0
    assert holdout_body["expected_profit"] == 0.0

    active_resp = client.post(
        "/predict-offer",
        json={"user_id": active_user, "features": _features()},
    )
    assert active_resp.status_code == 200
    body = active_resp.json()
    assert body["is_holdout"] is False
    assert body["assigned_arm"] in (1, 2)
    assert body["expected_profit"] > 0

    # Same user twice gives identical decision.
    second = client.post(
        "/predict-offer",
        json={"user_id": active_user, "features": _features()},
    ).json()
    assert second["assigned_arm"] == body["assigned_arm"]
    assert second["cate_estimates"] == body["cate_estimates"]


def test_sleeping_dog_negative_cate_is_control(api_artifact) -> None:
    """Negative CATE users must receive treatment 0."""

    class NegativeModel:
        """Stub model returning a negative CATE."""

        def predict_cate(self, X: np.ndarray) -> np.ndarray:
            """Return negative CATE values."""
            return np.full(len(X), -0.3, dtype=float)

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


def test_score_endpoint_latency_sla(client: TestClient) -> None:
    """p95 latency of /predict-offer must be under 50ms."""
    for i in range(3):
        client.post("/predict-offer", json={"user_id": f"api_warm_{i}", "features": _features()})
    timings: list[float] = []
    for i in range(25):
        start = time.perf_counter()
        response = client.post(
            "/predict-offer", json={"user_id": f"api_lat_{i}", "features": _features()}
        )
        timings.append((time.perf_counter() - start) * 1000.0)
        assert response.status_code == 200
    p95 = float(np.percentile(timings, 95))
    assert p95 < 50.0, f"p95 latency {p95:.2f}ms exceeded 50ms SLA"


def test_metrics_endpoint(client: TestClient) -> None:
    """Metrics endpoint reports counters, latency quantiles, and arm distribution."""
    for i in range(3):
        client.post("/predict-offer", json={"user_id": f"api_metrics_{i}", "features": _features()})
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["request_count"] >= 3
    assert body["p95_latency_ms"] >= 0
    assert body["latency_sla_ms"] == 50.0
    assert isinstance(body["arm_counts"], dict)
    assert body["audit_log_count"] == body["request_count"]
