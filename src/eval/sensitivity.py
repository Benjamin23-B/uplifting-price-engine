"""Rosenbaum bounds and unobserved confounding stress tests."""

from __future__ import annotations

import numpy as np


def rosenbaum_bounds(effects: np.ndarray, gamma_grid: list[float]) -> np.ndarray:
    """Compute sensitivity bounds across a grid of Rosenbaum gamma values."""
    raise NotImplementedError


def confounding_stress_test(
    cate_estimates: np.ndarray,
    gamma: float,
) -> dict[str, float]:
    """Stress-test CATE estimates under an assumed unobserved confounder strength."""
    raise NotImplementedError
