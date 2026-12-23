"""Margin floors, sleeping-dog suppression, and SHA-256 global holdout routing."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def deterministic_holdout(user_id: str, holdout_fraction: float = 0.10) -> bool:
    """Deterministically route a user to holdout via SHA-256 hashing.

    Args:
        user_id: Unique user identifier.
        holdout_fraction: Fraction of traffic routed to control holdout.

    Returns:
        True if the user is in the global holdout.

    Raises:
        ValueError: If holdout_fraction is outside ``[0, 1]``.
    """
    if not 0.0 <= holdout_fraction <= 1.0:
        raise ValueError("holdout_fraction must be in [0, 1].")
    digest = hashlib.sha256(str(user_id).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(2**64)
    return bool(bucket < holdout_fraction)


def apply_guardrails(
    candidates: pd.DataFrame,
    margin_floor: float = 0.0,
    sleeping_dog_threshold: float = 0.0,
    holdout_fraction: float = 0.10,
    user_id_col: str = "user_id",
    arm_col: str = "arm",
    cate_col: str = "cate",
    profit_col: str = "expected_profit",
    ucb_col: str | None = "ucb",
    control_arm: int = 0,
) -> pd.DataFrame:
    """Apply sleeping-dog, margin-floor, and holdout guardrails to candidates.

    Sleeping-dog protection strictly forbids any non-control arm when the
    shrunk CATE is negative (or when a provided upper confidence bound is
    negative). Non-control arms also require positive expected profit at or
    above ``margin_floor``. Holdout users are routed to the control arm.

    Args:
        candidates: Long-format candidate table with one row per user/arm.
        margin_floor: Minimum acceptable expected profit for non-control arms.
        sleeping_dog_threshold: Optional positive threshold; negative CATE is
            always suppressed regardless of this value.
        holdout_fraction: Deterministic SHA-256 holdout fraction.
        user_id_col: User identifier column.
        arm_col: Treatment arm column.
        cate_col: Predicted CATE column.
        profit_col: Expected incremental net profit column.
        ucb_col: Optional upper confidence bound column (default ``"ucb"``).
        control_arm: Identifier of the control arm (default 0).

    Returns:
        Copy of the candidate table with ``is_holdout``, ``eligible``, and
        ``guardrail_reason`` columns.

    Raises:
        ValueError: If required columns are missing.
    """
    required = {user_id_col, arm_col, cate_col, profit_col}
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"Missing candidate columns: {sorted(missing)}")

    out = candidates.copy()
    threshold = max(0.0, float(sleeping_dog_threshold))
    arms = out[arm_col].astype(int)
    is_control = arms == control_arm

    out["is_holdout"] = [
        deterministic_holdout(str(uid), holdout_fraction) for uid in out[user_id_col]
    ]
    neg_cate = out[cate_col].astype(float) < threshold
    ucb_violation = pd.Series(False, index=out.index)
    if ucb_col is not None and ucb_col in out.columns:
        ucb_violation = out[ucb_col].astype(float) < 0.0
    profit = out[profit_col].astype(float)
    profit_ok = (profit > 0.0) & (profit >= float(margin_floor))

    non_control_ok = (
        (~out["is_holdout"]) & (~neg_cate) & (~ucb_violation) & profit_ok
    )
    eligible = is_control | non_control_ok

    reasons: list[str] = []
    for idx in out.index:
        if bool(is_control.loc[idx]):
            reasons.append("control")
        elif bool(out.loc[idx, "is_holdout"]):
            reasons.append("holdout")
        elif bool(neg_cate.loc[idx]):
            reasons.append("sleeping_dog")
        elif bool(ucb_violation.loc[idx]):
            reasons.append("negative_ucb")
        elif not bool(profit_ok.loc[idx]):
            reasons.append("margin_floor")
        else:
            reasons.append("eligible")

    out["eligible"] = eligible.astype(bool)
    out["guardrail_reason"] = reasons
    return out
