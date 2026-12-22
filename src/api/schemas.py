"""Pydantic v2 request/response contracts for real-time scoring."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ScoreRequest(BaseModel):
    customer_id: str
    features: dict[str, float] = Field(default_factory=dict)


class ScoreResponse(BaseModel):
    customer_id: str
    predicted_cate: float
    recommended_arm: str
    expected_profit: float
    eligible: bool
