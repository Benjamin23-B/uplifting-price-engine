"""Uplift evaluation metrics: Qini, AUUC, Uplift@k, and IPW policy value."""

from __future__ import annotations

import numpy as np
import pandas as pd


def qini_coefficient(y: np.ndarray, treatment: np.ndarray, score: np.ndarray) -> float:
    """Compute the Qini coefficient."""
    raise NotImplementedError


def auuc(y: np.ndarray, treatment: np.ndarray, score: np.ndarray) -> float:
    """Compute the Area Under the Uplift Curve."""
    raise NotImplementedError


def uplift_at_k(
    y: np.ndarray,
    treatment: np.ndarray,
    score: np.ndarray,
    k: float,
) -> float:
    """Compute uplift among the top k fraction of scored customers."""
    raise NotImplementedError


def ipw_policy_value(
    y: np.ndarray,
    treatment: np.ndarray,
    propensities: np.ndarray,
    policy_assignment: np.ndarray,
) -> float:
    """Estimate policy value using inverse propensity weighting."""
    raise NotImplementedError
