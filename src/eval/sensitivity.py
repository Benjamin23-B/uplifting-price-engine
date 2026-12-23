"""Rosenbaum bounds and unobserved confounding stress tests."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _bias_fraction(gamma: float) -> float:
    """Convert a Rosenbaum odds ratio gamma into a bounded bias fraction.

    Args:
        gamma: Sensitivity odds ratio (>= 1).

    Returns:
        Bias fraction ``(gamma - 1) / (gamma + 1)`` in ``[0, 1)``.

    Raises:
        ValueError: If gamma < 1.
    """
    if gamma < 1.0:
        raise ValueError("Rosenbaum gamma must be >= 1.")
    return (gamma - 1.0) / (gamma + 1.0)


def rosenbaum_bounds(
    effects: np.ndarray,
    gamma_grid: Sequence[float],
) -> np.ndarray:
    """Compute approximate Rosenbaum sensitivity bounds over a gamma grid.

    Under an unobserved confounder with odds ratio gamma, the estimated mean
    effect can shift by at most ``((gamma-1)/(gamma+1)) * mean(|effect|)`` in
    either direction. At ``gamma = 1`` the bounds collapse to the point estimate.

    Args:
        effects: Borehole/unit-level effect estimates.
        gamma_grid: Sequence of sensitivity parameters ``gamma >= 1``.

    Returns:
        Array of shape ``(len(gamma_grid), 2)`` with columns
        ``[lower_bound, upper_bound]``.

    Raises:
        ValueError: If effects are empty or gamma_grid has invalid values.
    """
    arr = np.asarray(effects, dtype=float).reshape(-1)
    if len(arr) == 0:
        raise ValueError("effects must not be empty.")
    grid = np.asarray(gamma_grid, dtype=float).reshape(-1)
    if len(grid) == 0:
        raise ValueError("gamma_grid must not be empty.")
    mean_effect = float(np.mean(arr))
    mean_abs = float(np.mean(np.abs(arr)))
    bounds = np.empty((len(grid), 2), dtype=float)
    for i, gamma in enumerate(grid):
        frac = _bias_fraction(float(gamma))
        shift = frac * mean_abs
        bounds[i, 0] = mean_effect - shift
        bounds[i, 1] = mean_effect + shift
    return bounds


def confounding_stress_test(
    cate_estimates: np.ndarray,
    gamma: float,
) -> dict[str, float]:
    """Stress-test CATE estimates under unobserved confounding strength gamma.

    Args:
        cate_estimates: Estimated CATE values.
        gamma: Rosenbaum sensitivity odds ratio (>= 1).

    Returns:
        Dictionary containing the point mean CATE, lower/upper mean bounds,
        attenuation factor, and share of positive effects under the lower bound.

    Raises:
        ValueError: If cate_estimates is empty or gamma < 1.
    """
    arr = np.asarray(cate_estimates, dtype=float).reshape(-1)
    if len(arr) == 0:
        raise ValueError("cate_estimates must not be empty.")
    frac = _bias_fraction(float(gamma))
    mean_cate = float(np.mean(arr))
    std_cate = float(np.std(arr))
    shift = frac * float(np.mean(np.abs(arr)))
    lower = mean_cate - shift
    upper = mean_cate + shift
    lower_arr = arr - shift
    return {
        "gamma": float(gamma),
        "mean_cate": mean_cate,
        "std_cate": std_cate,
        "lower_bound": lower,
        "upper_bound": upper,
        "attenuation_factor": 1.0 - frac,
        "fraction_positive": float(np.mean(arr > 0)),
        "fraction_positive_lower_bound": float(np.mean(lower_arr > 0)),
    }
