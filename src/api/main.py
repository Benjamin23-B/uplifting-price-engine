"""FastAPI real-time scoring and dual-threshold serving endpoint."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException

from src.api.schemas import HealthResponse, MetricsResponse, PredictOfferRequest, PredictOfferResponse
from src.policy.guardrails import deterministic_holdout
from src.policy.optimizer import select_arm_dual


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "config.yaml"
DEFAULT_MODEL_PATH = ROOT / "models" / "model_artifact.joblib"


def _load_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load configuration from a dictionary or the project YAML file.

    Args:
        config: Optional preloaded configuration.

    Returns:
        Configuration dictionary.
    """
    if config is not None:
        return config
    if DEFAULT_CONFIG_PATH.exists():
        return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    return {}


def _extract_settings(artifact: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Extract serving settings from the artifact with config fallbacks.

    Args:
        artifact: Loaded model artifact.
        config: Project configuration.

    Returns:
        Settings dictionary for scoring and guardrails.
    """
    policy_cfg = config.get("policy", {})
    treatments_cfg = config.get("treatments", {})
    serving_cfg = config.get("serving", {})
    arms = artifact.get("arms", treatments_cfg.get("arms", []))
    costs_raw = artifact.get("costs")
    if costs_raw is None:
        costs = {int(arm["id"]): float(arm["cost"]) for arm in arms}
    else:
        costs = {int(k): float(v) for k, v in costs_raw.items()}
    costs.setdefault(0, 0.0)
    n_features = int(config.get("data", {}).get("synthetic", {}).get("n_features", 15))
    feature_names = list(artifact.get("feature_names", [f"x{i}" for i in range(n_features)]))
    cate_scales_raw = artifact.get("cate_scales", {"1": 1.0, "2": 1.5})
    cate_scales = {int(k): float(v) for k, v in cate_scales_raw.items()}
    dual = dict(policy_cfg.get("dual_threshold", {}))
    dual.update(artifact.get("dual_threshold", {}))
    return {
        "feature_names": feature_names,
        "costs": costs,
        "cate_scales": cate_scales,
        "baseline_margin": float(
            artifact.get("baseline_margin", policy_cfg.get("baseline_margin", 1.0))
        ),
        "margin_floor": float(artifact.get("margin_floor", policy_cfg.get("margin_floor", 0.0))),
        "sleeping_dog_threshold": float(
            artifact.get("sleeping_dog_threshold", policy_cfg.get("sleeping_dog_threshold", 0.0))
        ),
        "holdout_fraction": float(
            artifact.get(
                "holdout_fraction",
                treatments_cfg.get("global_holdout_fraction", 0.10),
            )
        ),
        "dual_threshold": dual,
        "latency_sla_ms": float(serving_cfg.get("latency_sla_ms", 50.0)),
        "model_name": str(artifact.get("model_name", "unknown")),
        "model_version": str(artifact.get("model_version", "0.1.0")),
        "default_mu0": float(artifact.get("default_mu0", 0.2)),
    }


def _predict_mu0(model: Any, X: np.ndarray, default: float) -> float:
    """Predict baseline outcome mu0 for a single feature row.

    Args:
        model: Optional fitted baseline outcome model.
        X: Feature matrix of shape ``(1, n_features)``.
        default: Fallback mu0 when no model is available.

    Returns:
        Baseline outcome prediction.
    """
    if model is None:
        return float(default)
    try:
        if hasattr(model, "predict_proba"):
            return float(np.asarray(model.predict_proba(X))[0, 1])
        return float(np.asarray(model.predict(X)).reshape(-1)[0])
    except Exception:
        return float(default)


def _score_customer(
    artifact: dict[str, Any],
    settings: dict[str, Any],
    features: dict[str, float],
    user_id: str,
) -> dict[str, Any]:
    """Compute CATE estimates and a served arm for one customer.

    Args:
        artifact: Model artifact dictionary.
        settings: Serving settings extracted from artifact/config.
        features: Feature mapping from request.
        user_id: User identifier.

    Returns:
        Decision dictionary with CATEs, assigned arm, profit, cost, holdout flag.

    Raises:
        HTTPException: If required features are missing or unexpected.
    """
    feature_names = settings["feature_names"]
    missing = [name for name in feature_names if name not in features]
    extra = [name for name in features if name not in feature_names]
    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={"missing_features": missing, "unexpected_features": extra},
        )

    is_holdout = deterministic_holdout(user_id, settings["holdout_fraction"])
    if is_holdout:
        cate_estimates = {"0": 0.0}
        for arm_id in settings["costs"]:
            if int(arm_id) != 0:
                cate_estimates[str(int(arm_id))] = 0.0
        return {
            "cate_estimates": cate_estimates,
            "assigned_arm": 0,
            "expected_profit": 0.0,
            "expected_cost": 0.0,
            "is_holdout": True,
        }

    X = np.array([[float(features[name]) for name in feature_names]], dtype=float)
    model = artifact["model"]
    tau = float(np.asarray(model.predict_cate(X)).reshape(-1)[0])
    cate_estimates: dict[str, float] = {"0": 0.0}
    for arm_id, scale in settings["cate_scales"].items():
        if int(arm_id) == 0:
            continue
        cate_estimates[str(int(arm_id))] = float(tau * scale)

    ucb_negative = False
    if hasattr(model, "predict_cate_interval"):
        try:
            _, upper = model.predict_cate_interval(X, alpha=0.10)
            ucb_negative = bool(float(np.asarray(upper).reshape(-1)[0]) < 0.0)
        except Exception:
            ucb_negative = False

    mu0 = _predict_mu0(artifact.get("mu0_model"), X, settings["default_mu0"])
    arm, profit, cost = select_arm_dual(
        cate_estimates,
        mu0=mu0,
        costs=settings["costs"],
        baseline_margin=settings["baseline_margin"],
        shadow_price=float(artifact.get("shadow_price", 0.0)),
        margin_floor=settings["margin_floor"],
        sleeping_dog_threshold=settings["sleeping_dog_threshold"],
    )

    dual = settings["dual_threshold"]
    min_cate = float(dual.get("persuadable_min_cate", 0.0))
    max_cost_per_cate = float(dual.get("max_cost_per_positive_cate", float("inf")))
    if arm != 0:
        arm_cate = float(cate_estimates.get(str(arm), 0.0))
        cost_per_positive_cate = cost / max(arm_cate, 1e-12)
        if arm_cate < min_cate or cost_per_positive_cate > max_cost_per_cate:
            arm, profit, cost = 0, 0.0, 0.0
    if ucb_negative:
        arm, profit, cost = 0, 0.0, 0.0

    return {
        "cate_estimates": cate_estimates,
        "assigned_arm": int(arm),
        "expected_profit": float(profit) if arm != 0 else 0.0,
        "expected_cost": float(cost) if arm != 0 else 0.0,
        "is_holdout": False,
    }


def create_app(
    artifact: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    artifact_path: Path | str | None = None,
) -> FastAPI:
    """Create the FastAPI serving application.

    Args:
        artifact: Optional in-memory model artifact (useful for tests).
        config: Optional configuration dictionary.
        artifact_path: Optional path to a joblib model artifact.

    Returns:
        Configured FastAPI application.
    """
    cfg = _load_config(config)
    app = FastAPI(title="Uplift Pricing Engine", version="0.1.0")

    app.state.artifact = artifact
    app.state.config = cfg
    app.state.artifact_path = Path(
        artifact_path
        if artifact_path is not None
        else cfg.get("paths", {}).get("model_path", DEFAULT_MODEL_PATH)
    )
    if app.state.artifact is None and artifact_path is not None and Path(artifact_path).exists():
        app.state.artifact = joblib.load(Path(artifact_path))
    app.state.settings = (
        _extract_settings(app.state.artifact, cfg)
        if app.state.artifact is not None
        else {
            "feature_names": [
                f"x{i}"
                for i in range(int(cfg.get("data", {}).get("synthetic", {}).get("n_features", 15)))
            ],
            "costs": {0: 0.0, 1: 0.1, 2: 0.2},
            "cate_scales": {1: 1.0, 2: 1.5},
            "baseline_margin": 1.0,
            "margin_floor": 0.0,
            "sleeping_dog_threshold": 0.0,
            "holdout_fraction": 0.10,
            "dual_threshold": {},
            "latency_sla_ms": 50.0,
            "model_name": "none",
            "model_version": "0.1.0",
            "default_mu0": 0.2,
        }
    )
    app.state.lock = Lock()
    app.state.latencies_ms: list[float] = []
    app.state.request_count = 0
    app.state.error_count = 0
    app.state.holdout_count = 0
    app.state.arm_counts: dict[str, int] = {}
    app.state.audit_log: list[dict[str, Any]] = []

    def ensure_artifact() -> dict[str, Any] | None:
        """Lazy-load the model artifact from disk if not already available.

        Returns:
            Loaded artifact dictionary or None if unavailable.
        """
        if app.state.artifact is None and app.state.artifact_path.exists():
            app.state.artifact = joblib.load(app.state.artifact_path)
            app.state.settings = _extract_settings(app.state.artifact, app.state.config)
        return app.state.artifact

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Report service and model readiness.

        Returns:
            Health response payload.
        """
        art = ensure_artifact()
        return HealthResponse(
            status="ok",
            model_loaded=art is not None,
            model_name=app.state.settings["model_name"] if art is not None else "none",
            model_version=app.state.settings["model_version"] if art is not None else "0.1.0",
        )

    @app.post("/predict-offer", response_model=PredictOfferResponse)
    def predict_offer(request: PredictOfferRequest) -> PredictOfferResponse:
        """Score a customer and return a personalized offer decision.

        Args:
            request: Validated offer request payload.

        Returns:
            Scored offer response.

        Raises:
            HTTPException: If model artifact or features are unavailable.
        """
        start = perf_counter()
        art = ensure_artifact()
        if art is None:
            with app.state.lock:
                app.state.error_count += 1
            raise HTTPException(status_code=503, detail="Model artifact is not loaded.")
        try:
            decision = _score_customer(art, app.state.settings, request.features, request.user_id)
        except HTTPException:
            with app.state.lock:
                app.state.error_count += 1
            raise

        request_id = request.request_id or uuid4().hex
        latency_ms = (perf_counter() - start) * 1000.0
        record = {
            "request_id": request_id,
            "user_id": request.user_id,
            "cate_estimates": decision["cate_estimates"],
            "assigned_arm": decision["assigned_arm"],
            "shadow_price": float(art.get("shadow_price", 0.0)),
            "is_holdout": decision["is_holdout"],
            "latency_ms": float(latency_ms),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with app.state.lock:
            app.state.request_count += 1
            if decision["is_holdout"]:
                app.state.holdout_count += 1
            arm_key = str(decision["assigned_arm"])
            app.state.arm_counts[arm_key] = app.state.arm_counts.get(arm_key, 0) + 1
            app.state.latencies_ms.append(latency_ms)
            app.state.audit_log.append(record)

        return PredictOfferResponse(
            request_id=request_id,
            user_id=request.user_id,
            cate_estimates=decision["cate_estimates"],
            assigned_arm=decision["assigned_arm"],
            shadow_price=float(art.get("shadow_price", 0.0)),
            expected_profit=decision["expected_profit"],
            expected_cost=decision["expected_cost"],
            is_holdout=decision["is_holdout"],
            model_version=app.state.settings["model_version"],
        )

    @app.get("/metrics", response_model=MetricsResponse)
    def metrics() -> MetricsResponse:
        """Return serving counters and latency quantiles.

        Returns:
            Metrics response payload.
        """
        with app.state.lock:
            latencies = np.asarray(app.state.latencies_ms, dtype=float)
            request_count = app.state.request_count
            error_count = app.state.error_count
            holdout_count = app.state.holdout_count
            arm_counts = dict(app.state.arm_counts)
            audit_count = len(app.state.audit_log)
        p50 = float(np.percentile(latencies, 50)) if len(latencies) else 0.0
        p95 = float(np.percentile(latencies, 95)) if len(latencies) else 0.0
        holdout_rate = float(holdout_count / request_count) if request_count else 0.0
        art = app.state.artifact
        return MetricsResponse(
            request_count=request_count,
            error_count=error_count,
            p50_latency_ms=p50,
            p95_latency_ms=p95,
            latency_sla_ms=float(app.state.settings["latency_sla_ms"]),
            holdout_rate=holdout_rate,
            arm_counts=arm_counts,
            model_name=app.state.settings["model_name"],
            shadow_price=float(art.get("shadow_price", 0.0)) if art is not None else 0.0,
            audit_log_count=audit_count,
        )

    return app


def flush_audit_log(app: FastAPI, path: Path | str) -> Path:
    """Flush in-memory audit records to a Parquet file.

    Args:
        app: FastAPI app with an ``audit_log`` state list.
        path: Destination Parquet path.

    Returns:
        Path of the written Parquet file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = list(getattr(app.state, "audit_log", []))
    rows = []
    for rec in records:
        row = dict(rec)
        if isinstance(row.get("cate_estimates"), dict):
            row["cate_estimates"] = json.dumps(row["cate_estimates"], sort_keys=True)
        rows.append(row)
    columns = [
        "request_id",
        "user_id",
        "cate_estimates",
        "assigned_arm",
        "shadow_price",
        "is_holdout",
        "latency_ms",
        "timestamp",
    ]
    df = pd.DataFrame(rows, columns=columns)
    df.to_parquet(out_path, index=False)
    return out_path


app = create_app()
