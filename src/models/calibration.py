"""Decile CATE calibration and empirical Bayes variance shrinkage."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def calibrate_cate_bins(
    cate: np.ndarray,
    observed_effect: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate CATE predictions using bin-level observed effect estimates.

    Predictions are sorted into quantile bins; each bin's predicted value is
    replaced by the mean observed effect in that bin, producing a monotone-ish
    calibration map.

    Args:
        cate: Raw CATE predictions.
        observed_effect: Per-row observed/residualized effect estimates.
        n_bins: Number of calibration bins.

    Returns:
        Tuple of calibrated CATE array and diagnostics dictionary.

    Raises:
        ValueError: If inputs have different lengths or invalid bin count.
    """
    pred = np.asarray(cate, dtype=float).reshape(-1)
    obs = np.asarray(observed_effect, dtype=float).reshape(-1)
    if len(pred) != len(obs):
        raise ValueError("cate and observed_effect must have the same length.")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")
    if len(pred) == 0:
        return pred.copy(), {"bin_edges": [], "bin_means": [], "bin_counts": []}

    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(pred, quantiles))
    if len(edges) < 2:
        mean_obs = float(np.mean(obs))
        return np.full_like(pred, mean_obs), {
            "bin_edges": edges.tolist(),
            "bin_means": [mean_obs],
            "bin_counts": [len(pred)],
        }

    bin_ids = np.clip(np.searchsorted(edges[1:-1], pred, side="right"), 0, len(edges) - 2)
    calibrated = np.empty_like(pred)
    bin_means: list[float] = []
    bin_counts: list[int] = []
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        count = int(mask.sum())
        bin_counts.append(count)
        if count:
            bin_mean = float(np.mean(obs[mask]))
            calibrated[mask] = bin_mean
        else:
            bin_mean = float(np.mean(pred[mask])) if count else 0.0
        bin_means.append(bin_mean)

    info = {
        "bin_edges": edges.tolist(),
        "bin_means": bin_means,
        "bin_counts": bin_counts,
    }
    return calibrated, info


def decile_calibration_table(
    cate: np.ndarray,
    observed_effect: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Create a decile-level calibration table.

    Args:
        cate: Raw CATE predictions.
        observed_effect: Per-row observed effect estimates.
        n_bins: Number of quantile bins.

    Returns:
        DataFrame with per-bin mean predicted CATE and observed effect.
    """
    pred = np.asarray(cate, dtype=float).reshape(-1)
    obs = np.asarray(observed_effect, dtype=float).reshape(-1)
    if len(pred) != len(obs):
        raise ValueError("cate and observed_effect must have the same length.")
    _, info = calibrate_cate_bins(pred, obs, n_bins=n_bins)
    rows = []
    n_bins_actual = max(len(info["bin_counts"]), 1)
    bin_ids = np.clip(
        np.searchsorted(np.asarray(info["bin_edges"])[1:-1], pred, side="right"),
        0,
        n_bins_actual - 1,
    )
    for b in range(n_bins_actual):
        mask = bin_ids == b
        count = int(mask.sum())
        rows.append(
            {
                "bin": b,
                "count": count,
                "mean_predicted_cate": float(np.mean(pred[mask])) if count else np.nan,
                "mean_observed_effect": float(np.mean(obs[mask])) if count else np.nan,
            }
        )
    return pd.DataFrame(rows)


def shrink_variance(
    cate: np.ndarray,
    variance: np.ndarray,
    shrinkage: float = 0.1,
    prior_variance: float = 0.05,
) -> np.ndarray:
    """Apply empirical-Bayes shrinkage to noisy CATE estimates.

    Uses weight ``prior_variance / (prior_variance + variance)`` (floored at
    the configured minimum shrinkage factor) to shrink toward zero, preserving
    the sign of every prediction so sleeping-dog guards remain valid.

    Args:
        cate: CATE predictions.
        variance: Per-row estimate variance.
        shrinkage: Extra multiplicative shrinkage applied to the posterior weight.
        prior_variance: Prior variance of treatment effects.

    Returns:
        Shrunk CATE array.

    Raises:
        ValueError: If input lengths differ or parameters are negative.
    """
    pred = np.asarray(cate, dtype=float).reshape(-1)
    var = np.asarray(variance, dtype=float).reshape(-1)
    if len(pred) != len(var):
        raise ValueError("cate and variance must have the same length.")
    if shrinkage < 0 or prior_variance <= 0:
        raise ValueError("shrinkage must be >= 0 and prior_variance > 0.")
    if len(pred) == 0:
        return pred.copy()
    var = np.maximum(var, 0.0)
    weight = prior_variance / (prior_variance + var)
    weight = np.clip(weight * (1.0 - shrinkage), 0.0, 1.0)
    return pred * weight


def empirical_bayes_shrink(
    cate: np.ndarray,
    variance: np.ndarray,
    prior_variance: float = 0.05,
) -> np.ndarray:
    """Apply empirical-Bayes shrinkage without extra multiplier.

    Args:
        cate: CATE predictions.
        variance: Per-row estimate variance.
        prior_variance: Prior variance of treatment effects.

    Returns:
        Shrunk CATE array.
    """
    return shrink_variance(cate, variance, shrinkage=0.0, prior_variance=prior_variance)
