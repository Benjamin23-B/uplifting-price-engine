"""Pydantic v2 request/response contracts for real-time scoring."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictOfferRequest(BaseModel):
    """Request payload for personalized offer scoring."""

    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, min_length=1)
    user_id: str = Field(min_length=1)
    features: dict[str, float] = Field(description="Feature name -> numeric value.")

    @field_validator("features")
    @classmethod
    def validate_features(cls, features: dict[str, float]) -> dict[str, float]:
        """Validate that features are present and finite.

        Args:
            features: Mapping of feature names to numeric values.

        Returns:
            Validated feature mapping.

        Raises:
            ValueError: If no features are supplied or a value is non-finite.
        """
        if not features:
            raise ValueError("features must not be empty.")
        for key, value in features.items():
            if not math.isfinite(float(value)):
                raise ValueError(f"Feature '{key}' must be finite.")
        return features


class PredictOfferResponse(BaseModel):
    """Response payload for a personalized treatment decision."""

    request_id: str
    user_id: str
    cate_estimates: dict[str, float]
    assigned_arm: int
    shadow_price: float
    expected_profit: float
    expected_cost: float
    is_holdout: bool
    model_version: str


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    model_loaded: bool
    model_name: str
    model_version: str


class MetricsResponse(BaseModel):
    """Runtime serving metrics payload."""

    request_count: int
    error_count: int
    p50_latency_ms: float
    p95_latency_ms: float
    latency_sla_ms: float
    holdout_rate: float
    arm_counts: dict[str, int]
    model_name: str
    shadow_price: float
    audit_log_count: int


class AuditRecord(BaseModel):
    """Structured audit log entry schema."""

    request_id: str
    user_id: str
    cate_estimates: dict[str, Any]
    assigned_arm: int
    shadow_price: float
    is_holdout: bool
    latency_ms: float
    timestamp: str
