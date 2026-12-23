"""Uplift evaluation metrics: Qini, AUUC, Uplift@k, and IPW policy value."""

from __future__ import annotations

import numpy as np


def _validate_binary_inputs(
    y: np.ndarray,
    treatment: np.ndarray,
    score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and coerce metric input arrays.

    Args:
        y: Observed outcomes.
        treatment: Binary treatment indicators.
        score: Model uplift scores (higher = prioritize treatment).

    Returns:
        Tuple of float arrays ``(y, treatment, score)``.

    Raises:
        ValueError: If inputs are empty, lengths differ, or treatment is non-binary.
    """
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    t_arr = np.asarray(treatment, dtype=float).reshape(-1)
    s_arr = np.asarray(score, dtype=float).reshape(-1)
    if len(y_arr) == 0:
        raise ValueError("Metric inputs must not be empty.")
    if not (len(y_arr) == len(t_arr) == len(s_arr)):
        raise ValueError("y, treatment, and score must have equal length.")
    if not np.isin(t_arr, [0.0, 1.0]).all():
        raise ValueError("treatment must be binary 0/1.")
    if not np.all(np.isfinite(s_arr)):
        raise ValueError("score must contain finite values.")
    return y_arr, t_arr, s_arr


def _sorted_curves(
    y: np.ndarray,
    treatment: np.ndarray,
    score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sorted cumulative uplift and Qini curves.

    Args:
        y: Outcomes.
        treatment: Binary treatment indicators.
        score: Uplift scores.

    Returns:
        Tuple ``(fractions, uplift_curve, qini_curve)`` including the origin.
    """
    order = np.argsort(-score, kind="mergesort")
    y_s = y[order]
    t_s = treatment[order]
    n = len(y_s)

    cum_t = np.cumsum(t_s == 1)
    cum_c = np.cumsum(t_s == 0)
    cum_yt = np.cumsum(y_s * (t_s == 1))
    cum_yc = np.cumsum(y_s * (t_s == 0))

    rate_t = np.divide(cum_yt, cum_t, out=np.zeros_like(cum_yt), where=cum_t > 0)
    rate_c = np.divide(cum_yc, cum_c, out=np.zeros_like(cum_yc), where=cum_c > 0)
    uplift = np.where(
        (cum_t > 0) & (cum_c > 0),
        (rate_t - rate_c) * (cum_t + cum_c),
        0.0,
    )
    qini = np.where(
        cum_c > 0,
        cum_yt - cum_yc * np.divide(cum_t, cum_c, out=np.zeros_like(cum_yt, dtype=float), where=cum_c > 0),
        0.0,
    )

    fractions = np.arange(1, n + 1, dtype=float) / n
    fractions = np.concatenate([[0.0], fractions])
    return fractions, np.concatenate([[0.0], uplift]), np.concatenate([[0.0], qini])


def qini_coefficient(y: np.ndarray, treatment: np.ndarray, score: np.ndarray) -> float:
    """Compute the normalized Qini coefficient.

    The Qini curve is ``Q(k) = Y_T(k) - Y_C(k) * N_T(k) / N_C(k)`` along the
    cumulative population sorted by descending score. The coefficient is the
    area between the Qini curve and the random-targeting diagonal, normalized
    by sample size.

    Args:
        y: Observed binary outcomes.
        treatment: Binary treatment indicators.
        score: Model uplift scores.

    Returns:
        Qini coefficient (higher is better; 0 for no ranking skill).
    """
    y_arr, t_arr, s_arr = _validate_binary_inputs(y, treatment, score)
    if len(np.unique(t_arr)) < 2:
        return 0.0
    frac, _, qini = _sorted_curves(y_arr, t_arr, s_arr)
    diagonal = qini[-1] * frac
    area = float(np.trapezoid(qini - diagonal, frac))
    return area / len(y_arr)


def auuc(y: np.ndarray, treatment: np.ndarray, score: np.ndarray) -> float:
    """Compute the normalized Area Under the Uplift Curve.

    Uses the SKILLS.md cumulative incremental conversion formula
    ``U(k) = (Y_T(k)/N_T(k) - Y_C(k)/N_C(k)) * (N_T(k) + N_C(k))`` and
    integrates the area between the model curve and random-targeting diagonal,
    normalized by sample size.

    Args:
        y: Observed outcomes.
        treatment: Binary treatment indicators.
        score: Model uplift scores.

    Returns:
        AUUC value (higher is better).
    """
    y_arr, t_arr, s_arr = _validate_binary_inputs(y, treatment, score)
    if len(np.unique(t_arr)) < 2:
        return 0.0
    frac, uplift, _ = _sorted_curves(y_arr, t_arr, s_arr)
    diagonal = uplift[-1] * frac
    area = float(np.trapezoid(uplift - diagonal, frac))
    return area / len(y_arr)


def uplift_at_k(
    y: np.ndarray,
    treatment: np.ndarray,
    score: np.ndarray,
    k: float = 0.20,
) -> float:
    """Compute uplift among the top ``k`` fraction of scored users.

    Args:
        y: Observed outcomes.
        treatment: Binary treatment indicators.
        score: Model uplift scores.
        k: Fraction of the population to target (0 < k <= 1).

    Returns:
        Difference in mean outcomes between treated and control in the top-k group.

    Raises:
        ValueError: If ``k`` is outside ``(0, 1]``.
    """
    if not 0.0 < k <= 1.0:
        raise ValueError("k must be in (0, 1].")
    y_arr, t_arr, s_arr = _validate_binary_inputs(y, treatment, score)
    n_top = max(1, int(np.ceil(k * len(y_arr))))
    order = np.argsort(-s_arr, kind="mergesort")[:n_top]
    y_top = y_arr[order]
    t_top = t_arr[order]
    treated = y_top[t_top == 1]
    control = y_top[t_top == 0]
    if len(treated) == 0 or len(control) == 0:
        return 0.0
    return float(np.mean(treated) - np.mean(control))


def ipw_policy_value(
    y: np.ndarray,
    treatment: np.ndarray,
    propensities: np.ndarray,
    policy_assignment: np.ndarray,
    cost_per_treatment: float = 0.0,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> float:
    """Estimate policy value using inverse propensity weighting.

    Propensities are clipped to ``[clip_min, clip_max]`` before weighting per
    the causal guardrail. The estimator is
    ``(1/N) sum_i I(T_i == pi(X_i)) * NetMargin_i / P(T_i = pi(X_i) | X_i)``.

    Args:
        y: Observed outcomes.
        treatment: Observed binary treatment indicators.
        propensities: Estimated propensity scores ``e(x) = P(T=1|X)``.
        policy_assignment: Policy action per user (0 or 1).
        cost_per_treatment: Cost subtracted from outcome for treated units.
        clip_min: Lower propensity clipping bound.
        clip_max: Upper propensity clipping bound.

    Returns:
        Estimated IPW policy value.

    Raises:
        ValueError: If inputs are invalid or lengths differ.
    """
    y_arr, t_arr, _ = _validate_binary_inputs(y, treatment, np.zeros_like(np.asarray(y, dtype=float)))
    e_arr = np.asarray(propensities, dtype=float).reshape(-1)
    policy = np.asarray(policy_assignment, dtype=float).reshape(-1)
    if not (len(y_arr) == len(e_arr) == len(policy)):
        raise ValueError("y, treatment, propensities, and policy_assignment must have equal length.")
    if not np.isin(policy, [0.0, 1.0]).all():
        raise ValueError("policy_assignment must be binary 0/1.")
    if not (0.0 < clip_min < clip_max < 1.0):
        raise ValueError("Require 0 < clip_min < clip_max < 1.")
    e_clipped = np.clip(e_arr, clip_min, clip_max)
    prob = np.where(policy == 1.0, e_clipped, 1.0 - e_clipped)
    net_margin = y_arr - cost_per_treatment * t_arr
    matched = (t_arr == policy).astype(float)
    return float(np.mean(matched * net_margin / prob))
