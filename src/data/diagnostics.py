"""Propensity overlap and covariate balance diagnostics."""

from __future__ import annotations

import pandas as pd


def standardized_mean_difference(
    treated: pd.DataFrame,
    control: pd.DataFrame,
    features: list[str],
) -> pd.Series:
    """Compute standardized mean differences between treated and control groups."""
    raise NotImplementedError("Implement SMD calculation.")


def propensity_overlap_report(
    propensities: pd.Series,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> dict[str, float]:
    """Summarize overlap (min/max/share clipped/out-of-bounds fraction)."""
    raise NotImplementedError("Implement propensity overlap diagnostics.")
