"""Verifies budget constraints and margin floors hold strictly."""

import numpy as np
import pandas as pd
import pytest

from src.policy.guardrails import deterministic_holdout
from src.policy.optimizer import allocate_budget, select_arm_dual


def _random_scores(n: int = 200, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    users = [f"u{i}" for i in range(n)]
    mu0 = rng.uniform(0.05, 0.5, n)
    tau = rng.normal(0.1, 0.15, n)
    frames = []
    for arm, scale in [(1, 1.0), (2, 1.4)]:
        frames.append(
            pd.DataFrame(
                {
                    "user_id": users,
                    "arm": arm,
                    "cate": tau * scale,
                    "mu0": mu0,
                    "ucb": tau * scale + 0.05,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_budget_constraint_holds() -> None:
    """MILP spend never exceeds the hard budget."""
    scores = _random_scores()
    costs = {0: 0.0, 1: 0.10, 2: 0.20}
    for budget in [0.0, 0.5, 2.0, 20.0]:
        alloc = allocate_budget(
            scores,
            costs=costs,
            budget=budget,
            margin_floor=0.005,
            baseline_margin=1.0,
            holdout_fraction=0.10,
        )
        assert alloc["expected_cost"].sum() <= budget + 1e-6
        assert alloc.attrs["total_cost"] <= budget + 1e-6
        assert alloc["expected_profit"].sum() >= -1e-9


def test_margin_floor_holds() -> None:
    """All non-control assigned arms meet margin floor and non-negative CATE."""
    scores = _random_scores()
    costs = {0: 0.0, 1: 0.10, 2: 0.20}
    floor = 0.02
    alloc = allocate_budget(
        scores,
        costs=costs,
        budget=5.0,
        margin_floor=floor,
        baseline_margin=1.0,
        holdout_fraction=0.10,
        sleeping_dog_threshold=0.0,
    )
    active = alloc[alloc["assigned_arm"] != 0]
    assert (active["expected_profit"] >= floor - 1e-9).all()
    assert (active["cate"] > 0).all()
    # Holdout users are deterministic SHA-256 control.
    for uid in alloc.loc[alloc["is_holdout"], "user_id"]:
        assert deterministic_holdout(uid, 0.10)
    assert (alloc.loc[alloc["is_holdout"], "assigned_arm"] == 0).all()


def test_online_dual_respects_shadow_price_monotonicity() -> None:
    """Higher shadow price makes expensive arms less attractive."""
    costs = {0: 0.0, 1: 0.10, 2: 0.20}
    cate = {1: 0.30, 2: 0.45}
    arm_low, _, _ = select_arm_dual(cate, mu0=0.3, costs=costs, shadow_price=0.0)
    arm_high, _, _ = select_arm_dual(cate, mu0=0.3, costs=costs, shadow_price=5.0)
    assert arm_low in (1, 2)
    assert arm_high == 0
    with pytest.raises(ValueError):
        select_arm_dual(cate, mu0=0.3, costs={0: 0.0, 1: 0.10}, margin_floor=-1.0)
