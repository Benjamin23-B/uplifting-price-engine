"""Phase 5 gate: budget optimizer, shadow price, and guardrails."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from src.policy.guardrails import apply_guardrails, deterministic_holdout
from src.policy.optimizer import allocate_budget, select_arm_dual


def _make_scores(n_users: int = 30, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_users):
        uid = f"user_{i:03d}"
        mu0 = float(rng.uniform(0.1, 0.4))
        tau = float(rng.normal(0.18, 0.12))
        for arm in (1, 2):
            arm_tau = tau if arm == 1 else 1.5 * tau
            rows.append(
                {
                    "user_id": uid,
                    "arm": arm,
                    "cate": arm_tau,
                    "mu0": mu0,
                    "ucb": arm_tau + 0.05,
                }
            )
    return pd.DataFrame(rows)


def test_deterministic_holdout_is_sha256_stable() -> None:
    """Holdout decision is deterministic, SHA-256 based, and roughly 10%."""
    uid = "user_123"
    expected_float = int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "big") / 2**64
    assert deterministic_holdout(uid, 0.10) == (expected_float < 0.10)
    decisions = [deterministic_holdout(f"user_{i}", 0.10) for i in range(5000)]
    rate = sum(decisions) / len(decisions)
    assert 0.07 < rate < 0.13
    assert deterministic_holdout(uid, 0.0) is False
    assert deterministic_holdout(uid, 1.0) is True
    with pytest.raises(ValueError):
        deterministic_holdout(uid, 1.5)


def test_guardrails_suppress_sleeping_dogs_and_margin_floor() -> None:
    """Negative CATE/UCB, margin floor, and holdout are strictly rejected."""
    candidates = pd.DataFrame(
        {
            "user_id": ["u1", "u2", "u3", "u4", "u5"],
            "arm": [1, 1, 1, 1, 1],
            "cate": [0.2, -0.05, 0.2, 0.2, 0.2],
            "expected_profit": [0.15, 0.15, 0.001, 0.15, 0.15],
            "ucb": [0.3, 0.1, 0.3, -0.01, 0.3],
        }
    )
    guarded = apply_guardrails(
        candidates,
        margin_floor=0.01,
        sleeping_dog_threshold=0.0,
        holdout_fraction=0.0,
    )
    reasons = dict(zip(guarded["user_id"], guarded["guardrail_reason"]))
    assert reasons["u1"] == "eligible"
    assert reasons["u2"] == "sleeping_dog"
    assert reasons["u3"] == "margin_floor"
    assert reasons["u4"] == "negative_ucb"
    assert not guarded.loc[guarded["user_id"] == "u2", "eligible"].iloc[0]

    # Holdout routes candidates to control eligibility.
    guarded_holdout = apply_guardrails(
        candidates.iloc[[0]], margin_floor=0.0, holdout_fraction=1.0
    )
    assert guarded_holdout["is_holdout"].iloc[0]
    assert guarded_holdout["guardrail_reason"].iloc[0] == "holdout"
    assert not guarded_holdout["eligible"].iloc[0]


def test_budget_constraint_and_zero_negative_cate_assignments() -> None:
    """Total spend <= B and no negative-CATE non-control assignments."""
    scores = _make_scores(n_users=60, seed=7)
    costs = {0: 0.0, 1: 0.10, 2: 0.20}
    budget = 1.0
    alloc = allocate_budget(
        scores,
        costs=costs,
        budget=budget,
        margin_floor=0.01,
        baseline_margin=1.0,
        holdout_fraction=0.0,
        sleeping_dog_threshold=0.0,
    )
    assert alloc["expected_cost"].sum() <= budget + 1e-6
    assert alloc.attrs["total_cost"] <= budget + 1e-6
    non_control = alloc[alloc["assigned_arm"] != 0]
    assert (non_control["cate"] > 0).all()
    assert (non_control["expected_profit"] >= 0.01 - 1e-9).all()
    assert alloc["assigned_arm"].isin([0, 1, 2]).all()
    assert len(alloc) == 60
    assert alloc.attrs["shadow_price"] >= 0.0
    assert (alloc["shadow_price"] == alloc.attrs["shadow_price"]).all()

    # Very small budget forces control for all users.
    tiny = allocate_budget(
        scores, costs=costs, budget=1e-9, margin_floor=0.01, holdout_fraction=0.0
    )
    assert (tiny["assigned_arm"] == 0).all()
    assert tiny["expected_cost"].sum() <= 1e-6

    with pytest.raises(ValueError):
        allocate_budget(scores, costs=costs, budget=-1.0)


def test_sleeping_dog_and_holdout_assign_control() -> None:
    """Negative CATE/UCB users and holdout users always receive treatment 0."""
    scores = pd.DataFrame(
        {
            "user_id": ["neg", "neg_ucb", "hold_me"],
            "arm": [1, 1, 1],
            "cate": [-0.2, 0.3, 0.3],
            "mu0": [0.2, 0.2, 0.2],
            "ucb": [0.1, -0.01, 0.5],
        }
    )
    costs = {0: 0.0, 1: 0.10}
    alloc = allocate_budget(
        scores,
        costs=costs,
        budget=100.0,
        margin_floor=0.0,
        baseline_margin=1.0,
        holdout_fraction=1.0,
        sleeping_dog_threshold=0.0,
    )
    assert (alloc["assigned_arm"] == 0).all()
    assert (alloc["cate"] == 0.0).all()
    assert (alloc["expected_profit"] == 0.0).all()

    # Non-holdout: only negative-CATE and negative-UCB users get control.
    alloc2 = allocate_budget(
        scores,
        costs=costs,
        budget=100.0,
        margin_floor=0.0,
        holdout_fraction=0.0,
        sleeping_dog_threshold=0.0,
    )
    assigned = dict(zip(alloc2["user_id"], alloc2["assigned_arm"]))
    assert assigned["neg"] == 0
    assert assigned["neg_ucb"] == 0
    assert assigned["hold_me"] == 1

    # Online dual solver respects sleeping dogs and shadow price.
    arm, profit, exp_cost = select_arm_dual(
        {1: -0.1}, mu0=0.2, costs=costs, shadow_price=0.0
    )
    assert arm == 0 and profit == 0.0 and exp_cost == 0.0
    arm2, profit2, exp_cost2 = select_arm_dual(
        {1: 0.3}, mu0=0.2, costs=costs, baseline_margin=1.0, shadow_price=0.0
    )
    assert arm2 == 1 and profit2 > 0 and exp_cost2 > 0
