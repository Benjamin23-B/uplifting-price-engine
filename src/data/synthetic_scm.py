"""Synthetic Structural Causal Model with known ground-truth CATE."""

from __future__ import annotations

import pandas as pd


def generate_synthetic_scm(
    n_samples: int = 20_000,
    n_features: int = 10,
    n_arms: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic data with columns for features, treatment, outcome, and true CATE.

    Returns a DataFrame containing a feature matrix, treatment assignment, observed outcome,
    propensity scores, and the ground-truth conditional average treatment effect.
    """
    raise NotImplementedError("Implement synthetic SCM data generation.")
