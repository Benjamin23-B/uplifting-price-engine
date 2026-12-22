"""FastAPI real-time scoring and dual-threshold serving endpoint."""

from __future__ import annotations

from fastapi import FastAPI

from src.api.schemas import ScoreRequest, ScoreResponse

app = FastAPI(title="Uplift Pricing Engine", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest) -> ScoreResponse:
    """Score a customer and route using the dual-threshold policy contract."""
    raise NotImplementedError("Load model artifacts and implement real-time scoring.")
