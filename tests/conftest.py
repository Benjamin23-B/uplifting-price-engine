"""Shared pytest fixtures for API tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from src.api.main import create_app


ROOT = Path(__file__).resolve().parents[1]


class ConstantCateModel:
    """Deterministic CATE stub used for API contract tests."""

    def __init__(self, value: float = 0.25) -> None:
        """Store the constant CATE value.

        Args:
            value: Constant CATE prediction.
        """
        self.value = float(value)

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        """Return the constant CATE for every row.

        Args:
            X: Feature matrix.

        Returns:
            Array filled with the constant CATE.
        """
        return np.full(len(X), self.value, dtype=float)


def make_artifact(value: float = 0.25, shadow_price: float = 0.0) -> dict[str, Any]:
    """Create a lightweight serving artifact for tests.

    Args:
        value: Constant CATE prediction from the stub model.
        shadow_price: Shadow price lambda* to store.

    Returns:
        Artifact dictionary compatible with ``create_app``.
    """
    config = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    return {
        "model": ConstantCateModel(value),
        "mu0_model": None,
        "model_name": "ConstantTestModel",
        "model_version": "0.1.0",
        "feature_names": [f"x{i}" for i in range(15)],
        "shadow_price": float(shadow_price),
        "costs": {"0": 0.0, "1": 0.10, "2": 0.20},
        "cate_scales": {"1": 1.0, "2": 1.5},
        "arms": config["treatments"]["arms"],
        "baseline_margin": 1.0,
        "margin_floor": float(config["policy"]["margin_floor"]),
        "sleeping_dog_threshold": 0.0,
        "holdout_fraction": 0.10,
        "dual_threshold": dict(config["policy"]["dual_threshold"]),
        "default_mu0": 0.2,
    }


def sample_features() -> dict[str, float]:
    """Return a valid feature payload for the 15-feature model.

    Returns:
        Feature mapping with all expected keys.
    """
    return {f"x{i}": 0.1 for i in range(15)}


@pytest.fixture
def api_artifact() -> dict[str, Any]:
    """Provide a standard positive-CATE serving artifact."""
    return make_artifact(0.25)


@pytest.fixture
def api_app(api_artifact: dict[str, Any]):
    """Provide a FastAPI app backed by the positive-CATE artifact."""
    return create_app(artifact=api_artifact)


@pytest.fixture
def client(api_app):
    """Provide a synchronous FastAPI TestClient."""
    with TestClient(api_app) as test_client:
        yield test_client
