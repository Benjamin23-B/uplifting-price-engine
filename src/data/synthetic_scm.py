"""Synthetic Structural Causal Model with known ground-truth CATE."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Apply the logistic link function.

    Args:
        x: Numeric array.

    Returns:
        Elementwise logistic transform of ``x``.
    """
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_scm(
    n_samples: int = 20_000,
    n_features: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic benchmark data with known heterogeneous treatment effects.

    Implements the Structural Causal Model from ``SKILLS.md``: mixed continuous,
    log-normal, and categorical covariates; confounded treatment assignment;
    nonlinear baseline outcome; and an explicit heterogeneous CATE that creates
    persuadables, sure things, lost causes, and sleeping dogs.

    Args:
        n_samples: Number of rows to generate.
        n_features: Total number of covariates (at least 5, default 15).
        seed: Random seed for deterministic generation.

    Returns:
        DataFrame with feature columns ``x0..x{n_features-1}``, ``treatment``,
        ``propensity``, ``mu0``, ``mu1``, ``true_cate``, ``outcome``,
        ``customer_id``, ``t_treat``, ``feature_time``, and ``event_time``.

    Raises:
        ValueError: If ``n_samples`` or ``n_features`` is invalid.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if n_features < 5:
        raise ValueError("n_features must be at least 5 for the SCM equations.")

    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    features: dict[str, np.ndarray] = {}
    for i in range(n_features):
        if i < 10:
            features[f"x{i}"] = rng.normal(0.0, 1.0, size=n_samples)
        elif i < 12:
            features[f"x{i}"] = rng.lognormal(mean=0.0, sigma=0.5, size=n_samples)
        elif i < 14:
            features[f"x{i}"] = rng.integers(0, 4, size=n_samples).astype(float)
        else:
            features[f"x{i}"] = rng.uniform(-1.5, 1.5, size=n_samples)

    X = pd.DataFrame(features)
    x0, x1, x2, x3, x4 = (
        X["x0"].to_numpy(),
        X["x1"].to_numpy(),
        X["x2"].to_numpy(),
        X["x3"].to_numpy(),
        X["x4"].to_numpy(),
    )

    logits = 0.8 * x0 - 0.5 * x1 + 0.3 * x2 * x3
    propensity = _sigmoid(logits)
    treatment = rng.binomial(1, propensity).astype(int)

    mu0 = _sigmoid(-1.2 + 0.6 * x0 + 0.4 * np.sin(x1) - 0.3 * x4)
    true_cate = 0.25 * (x0 > 0).astype(float) * np.tanh(x2) - 0.15 * (x3 > 1.0).astype(float)
    mu1 = np.clip(mu0 + true_cate, 0.001, 0.999)
    outcome_prob = np.where(treatment == 1, mu1, mu0)
    outcome = rng.binomial(1, outcome_prob).astype(int)

    base = pd.Timestamp("2025-01-01")
    treat_offset_days = rng.integers(0, 300, size=n_samples)
    t_treat = base + pd.to_timedelta(treat_offset_days, unit="D")
    feature_time = t_treat - pd.Timedelta(days=1)
    event_time = t_treat + pd.Timedelta(days=30)

    result = X.copy()
    result["customer_id"] = [f"cust_{i:06d}" for i in range(n_samples)]
    result["treatment"] = treatment
    result["propensity"] = propensity
    result["mu0"] = mu0
    result["mu1"] = mu1
    result["true_cate"] = mu1 - mu0
    result["outcome"] = outcome
    result["t_treat"] = t_treat
    result["feature_time"] = feature_time
    result["event_time"] = event_time
    return result
