"""Propensity overlap and covariate balance diagnostics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def clip_propensity(
    propensity: pd.Series | np.ndarray,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> np.ndarray:
    """Clip estimated propensities to the configured positivity range.

    Args:
        propensity: Estimated propensity scores.
        clip_min: Lower clipping bound.
        clip_max: Upper clipping bound.

    Returns:
        Clipped propensity array.

    Raises:
        ValueError: If clipping bounds are invalid.
    """
    if not (0.0 < clip_min < clip_max < 1.0):
        raise ValueError("Require 0 < clip_min < clip_max < 1.")
    arr = np.asarray(propensity, dtype=float)
    return np.clip(arr, clip_min, clip_max)


def standardized_mean_difference(
    treated: pd.DataFrame,
    control: pd.DataFrame,
    features: Sequence[str],
) -> pd.Series:
    """Compute standardized mean differences between treated and control groups.

    Args:
        treated: Treated-group observations.
        control: Control-group observations.
        features: Feature columns to compare.

    Returns:
        Series of standardized mean differences indexed by feature.
    """
    diffs: dict[str, float] = {}
    for feat in features:
        xt = treated[feat].astype(float)
        xc = control[feat].astype(float)
        mean_t, mean_c = float(xt.mean()), float(xc.mean())
        var_t, var_c = float(xt.var(ddof=1)), float(xc.var(ddof=1))
        pooled = np.sqrt(max((var_t + var_c) / 2.0, 1e-12))
        diffs[feat] = (mean_t - mean_c) / pooled
    return pd.Series(diffs, name="smd")


def _weighted_smd(
    df: pd.DataFrame,
    treatment_col: str,
    features: Sequence[str],
    weights: np.ndarray,
) -> pd.Series:
    """Compute weighted standardized mean differences.

    Args:
        df: Observation table.
        treatment_col: Binary treatment column.
        features: Feature columns.
        weights: Per-row IPW weights.

    Returns:
        Weighted SMD Series.
    """
    t = df[treatment_col].to_numpy()
    w = np.asarray(weights, dtype=float)
    out: dict[str, float] = {}
    for feat in features:
        x = df[feat].to_numpy(dtype=float)
        mask_t = t == 1
        mask_c = t == 0
        wt = w[mask_t]
        wc = w[mask_c]
        m_t = float(np.sum(wt * x[mask_t]) / max(np.sum(wt), 1e-12))
        m_c = float(np.sum(wc * x[mask_c]) / max(np.sum(wc), 1e-12))
        v_t = float(np.sum(wt * (x[mask_t] - m_t) ** 2) / max(np.sum(wt), 1e-12))
        v_c = float(np.sum(wc * (x[mask_c] - m_c) ** 2) / max(np.sum(wc), 1e-12))
        pooled = np.sqrt(max((v_t + v_c) / 2.0, 1e-12))
        out[feat] = (m_t - m_c) / pooled
    return pd.Series(out, name="smd_ipw")


def compute_ipw_weights(
    treatment: pd.Series | np.ndarray,
    propensity: pd.Series | np.ndarray,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> np.ndarray:
    """Compute inverse propensity weights using clipped propensities.

    Args:
        treatment: Binary treatment indicators.
        propensity: Estimated propensity scores.
        clip_min: Lower clipping bound.
        clip_max: Upper clipping bound.

    Returns:
        IPW weight array: ``T/e + (1-T)/(1-e)``.

    Raises:
        ValueError: If treatment is not binary or lengths differ.
    """
    t = np.asarray(treatment, dtype=float)
    e = clip_propensity(propensity, clip_min, clip_max)
    if len(t) != len(e):
        raise ValueError("Treatment and propensity lengths differ.")
    if not np.isin(t, [0.0, 1.0]).all():
        raise ValueError("Treatment must be binary 0/1.")
    return t / e + (1.0 - t) / (1.0 - e)


def propensity_overlap_report(
    propensities: pd.Series | np.ndarray,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> dict[str, float]:
    """Summarize positivity/overlap diagnostics for propensity scores.

    Args:
        propensities: Estimated propensity scores.
        clip_min: Lower clipping bound.
        clip_max: Upper clipping bound.

    Returns:
        Dictionary with range, mean, clipping, and overlap shares.
    """
    e = np.asarray(propensities, dtype=float)
    clipped = clip_propensity(e, clip_min, clip_max)
    return {
        "min": float(np.min(e)),
        "max": float(np.max(e)),
        "mean": float(np.mean(e)),
        "below_clip_fraction": float(np.mean(e < clip_min)),
        "above_clip_fraction": float(np.mean(e > clip_max)),
        "out_of_bounds_fraction": float(np.mean((e < clip_min) | (e > clip_max))),
        "clipped_min": float(np.min(clipped)),
        "clipped_max": float(np.max(clipped)),
    }


def balance_report(
    df: pd.DataFrame,
    treatment_col: str,
    features: Sequence[str],
    propensity_col: str,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> dict[str, object]:
    """Compare pre-IPW and post-IPW covariate balance.

    Args:
        df: Observation table with treatment, features, and propensity.
        treatment_col: Binary treatment column.
        features: Feature columns to evaluate.
        propensity_col: Estimated propensity column.
        clip_min: Lower propensity clipping bound.
        clip_max: Upper propensity clipping bound.

    Returns:
        Dictionary containing pre/post SMD Series, maxima, and balance flag.
    """
    treated = df[df[treatment_col] == 1]
    control = df[df[treatment_col] == 0]
    pre = standardized_mean_difference(treated, control, features)
    weights = compute_ipw_weights(
        df[treatment_col], df[propensity_col], clip_min, clip_max
    )
    post = _weighted_smd(df, treatment_col, features, weights)
    return {
        "smd_pre": pre,
        "smd_post_ipw": post,
        "max_abs_pre": float(pre.abs().max()),
        "max_abs_post_ipw": float(post.abs().max()),
        "all_balanced_post": bool(post.abs().max() < 0.10),
    }
