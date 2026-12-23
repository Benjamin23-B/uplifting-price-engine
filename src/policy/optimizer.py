"""Multi-arm knapsack / Lagrangian dual budget allocator using SciPy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix

from src.policy.guardrails import apply_guardrails


def _normalize_arm_id(arm: Any) -> int:
    """Normalize an arm identifier to an integer.

    Args:
        arm: Arm identifier.

    Returns:
        Integer arm id.

    Raises:
        ValueError: If the arm cannot be converted to an integer.
    """
    try:
        return int(arm)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Arm identifiers must be integer-like, got {arm!r}.") from exc


def _normalize_costs(costs: dict[Any, float]) -> dict[int, float]:
    """Normalize cost dictionary keys to integer arm ids.

    Args:
        costs: Mapping from arm id to discount cost.

    Returns:
        Normalized cost dictionary.
    """
    return {_normalize_arm_id(k): float(v) for k, v in costs.items()}


def _solve_shadow_price(
    profit: np.ndarray,
    cost: np.ndarray,
    user_index: np.ndarray,
    n_users: int,
    budget: float,
) -> float:
    """Solve the LP relaxation and extract the budget shadow price lambda*.

    Args:
        profit: Expected profit per candidate variable.
        cost: Expected cost per candidate variable.
        user_index: User index per candidate variable.
        n_users: Number of users.
        budget: Total promotional budget.

    Returns:
        Non-negative shadow price (marginal profit per unit budget).
    """
    n_vars = len(profit)
    if n_vars == 0:
        return 0.0
    user_rows = np.arange(n_users)
    a_eq = csr_matrix(
        (np.ones(n_vars), (user_index, np.arange(n_vars))),
        shape=(n_users, n_vars),
    )
    a_ub = csr_matrix(cost.reshape(1, -1))
    res = linprog(
        c=-profit,
        A_ub=a_ub,
        b_ub=np.array([budget]),
        A_eq=a_eq,
        b_eq=np.ones(n_users),
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not res.success or res.ineqlin is None or len(res.ineqlin.marginals) == 0:
        return 0.0
    return float(max(0.0, -res.ineqlin.marginals[0]))


def allocate_budget(
    scores: pd.DataFrame,
    costs: dict[Any, float],
    budget: float,
    margin_floor: float = 0.0,
    baseline_margin: float = 1.0,
    holdout_fraction: float = 0.10,
    sleeping_dog_threshold: float = 0.0,
    user_id_col: str = "user_id",
    arm_col: str = "arm",
    cate_col: str = "cate",
    mu0_col: str = "mu0",
    ucb_col: str | None = "ucb",
    control_arm: int = 0,
) -> pd.DataFrame:
    """Allocate at most one treatment arm per user under a hard budget.

    Forms a multiple-choice knapsack problem (MCKP) with binary variables
    ``z_{i,t}``: ``sum_t z_{i,t} = 1`` per user and total expected cost
    ``<= budget``. Arm-level expected cost and profit follow SKILLS.md:
    ``ExpectedCost = c_t * (mu0 + tau_t)`` and
    ``DeltaPi = tau_t * m0 - ExpectedCost``. Sleeping-dog, margin-floor, and
    holdout guardrails are applied before optimization. A shadow price lambda*
    is extracted from the LP relaxation and returned in ``attrs["shadow_price"]``.

    Args:
        scores: Long-format candidate table with user, arm, CATE, baseline
            outcome ``mu0``, and optional upper confidence bound ``ucb``.
        costs: Mapping from arm id to discount cost rate ``c_t``.
        budget: Hard total promotional budget ``B``.
        margin_floor: Minimum expected profit for non-control arms.
        baseline_margin: Baseline gross margin ``m0`` per incremental outcome.
        holdout_fraction: Deterministic global holdout fraction.
        sleeping_dog_threshold: Optional positive sleeping-dog threshold.
        user_id_col: User id column name.
        arm_col: Arm column name.
        cate_col: CATE column name.
        mu0_col: Baseline outcome column name.
        ucb_col: Optional UCB column name.
        control_arm: Control arm identifier (default 0).

    Returns:
        Per-user allocation DataFrame with ``assigned_arm``, ``cate``,
        ``expected_profit``, ``expected_cost``, ``is_holdout``, and
        ``shadow_price`` columns. ``attrs`` contains budget/profit summary.

    Raises:
        ValueError: If required columns are missing, budget is negative, or
            control arm is missing from ``costs``.
    """
    if budget < 0:
        raise ValueError("budget must be non-negative.")
    if margin_floor < 0:
        raise ValueError("margin_floor must be non-negative.")
    required = {user_id_col, arm_col, cate_col, mu0_col}
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"Missing score columns: {sorted(missing)}")

    cost_map = _normalize_costs(costs)
    cost_map.setdefault(int(control_arm), 0.0)
    if cost_map[int(control_arm)] != 0.0:
        raise ValueError("Control arm must have zero cost.")

    df = scores.copy()
    df[arm_col] = df[arm_col].map(_normalize_arm_id)
    df[user_id_col] = df[user_id_col].astype(str)

    # Preserve deterministic user ordering and ensure a control arm exists per user.
    user_ids = list(pd.unique(df[user_id_col]))
    user_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    has_control = set(df.loc[df[arm_col] == int(control_arm), user_id_col])
    missing_control = [uid for uid in user_ids if uid not in has_control]
    if missing_control:
        base_mu0 = df.groupby(user_id_col)[mu0_col].first()
        control_rows = pd.DataFrame(
            {
                user_id_col: missing_control,
                arm_col: int(control_arm),
                cate_col: 0.0,
                mu0_col: [float(base_mu0.loc[uid]) for uid in missing_control],
            }
        )
        if ucb_col in df.columns:
            control_rows[ucb_col] = 0.0
        df = pd.concat([df, control_rows], ignore_index=True)

    # Force exact zero CATE for control rows.
    is_ctrl = df[arm_col] == int(control_arm)
    df.loc[is_ctrl, cate_col] = 0.0
    if ucb_col is not None and ucb_col in df.columns:
        df[ucb_col] = df[ucb_col].astype(float)
    else:
        ucb_col = None

    cate_vals = df[cate_col].astype(float)
    mu0_vals = df[mu0_col].astype(float)
    rates = df[arm_col].map(lambda a: cost_map.get(int(a), 0.0)).astype(float)
    expected_cost = np.maximum(mu0_vals + cate_vals, 0.0) * rates
    expected_profit = np.where(
        is_ctrl,
        0.0,
        cate_vals * float(baseline_margin) - expected_cost.to_numpy(),
    )
    df["expected_cost"] = expected_cost.to_numpy()
    df["expected_profit"] = np.asarray(expected_profit, dtype=float)

    guarded = apply_guardrails(
        df,
        margin_floor=margin_floor,
        sleeping_dog_threshold=sleeping_dog_threshold,
        holdout_fraction=holdout_fraction,
        user_id_col=user_id_col,
        arm_col=arm_col,
        cate_col=cate_col,
        profit_col="expected_profit",
        ucb_col=ucb_col,
        control_arm=int(control_arm),
    )

    # Control candidates are always retained; invalid non-control arms are removed.
    is_control_mask = guarded[arm_col] == int(control_arm)
    valid = guarded[is_control_mask | guarded["eligible"]].copy()
    if valid.empty:
        raise RuntimeError("No feasible control candidates were found.")

    # Deduplicate control rows per user (keep first).
    ctrl = valid[valid[arm_col] == int(control_arm)].drop_duplicates(subset=[user_id_col], keep="first")
    nonctrl = valid[valid[arm_col] != int(control_arm)]
    candidates = pd.concat([ctrl, nonctrl], ignore_index=True)
    candidates["_user_idx"] = candidates[user_id_col].map(user_to_idx).astype(int)

    profits = candidates["expected_profit"].to_numpy(dtype=float)
    spend = candidates["expected_cost"].to_numpy(dtype=float)
    uidx = candidates["_user_idx"].to_numpy(dtype=int)
    n_users = len(user_ids)
    n_vars = len(candidates)

    user_matrix = csr_matrix(
        (np.ones(n_vars), (uidx, np.arange(n_vars))),
        shape=(n_users, n_vars),
    )
    budget_row = csr_matrix(spend.reshape(1, -1))
    constraints = [
        LinearConstraint(user_matrix, lb=np.ones(n_users), ub=np.ones(n_users)),
        LinearConstraint(budget_row, lb=-np.inf, ub=float(budget)),
    ]
    result = milp(
        c=-profits,
        integrality=np.ones(n_vars),
        bounds=Bounds(0.0, 1.0),
        constraints=constraints,
        options={"mip_rel_gap": 0.0},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"MILP budget optimization failed: {result.message}")

    shadow_price = _solve_shadow_price(profits, spend, uidx, n_users, float(budget))

    z = result.x
    chosen_rows: list[int] = []
    for u in range(n_users):
        mask = uidx == u
        local = np.where(mask)[0]
        if len(local) == 0:
            continue
        best_local = local[int(np.argmax(z[local]))]
        chosen_rows.append(int(best_local))
    chosen = candidates.iloc[chosen_rows].copy()

    out = chosen[[user_id_col, arm_col, cate_col, "expected_profit", "expected_cost", "is_holdout"]].copy()
    out = out.rename(columns={arm_col: "assigned_arm", cate_col: "cate"})
    out["shadow_price"] = shadow_price
    # Guarantee control for holdout/sleeping-dog users if any numerical drift occurs.
    out.loc[out["is_holdout"], "assigned_arm"] = int(control_arm)
    out.loc[out["is_holdout"], "cate"] = 0.0
    out.loc[out["is_holdout"], "expected_profit"] = 0.0
    out.loc[out["is_holdout"], "expected_cost"] = 0.0
    out.loc[out["assigned_arm"] == int(control_arm), "cate"] = 0.0
    out.loc[out["assigned_arm"] == int(control_arm), "expected_profit"] = 0.0
    out.loc[out["assigned_arm"] == int(control_arm), "expected_cost"] = 0.0

    out.attrs["shadow_price"] = shadow_price
    out.attrs["budget"] = float(budget)
    out.attrs["total_cost"] = float(out["expected_cost"].sum())
    out.attrs["total_profit"] = float(out["expected_profit"].sum())
    out.attrs["n_users"] = int(len(out))
    return out.reset_index(drop=True)


def select_arm_dual(
    cate_by_arm: dict[Any, float],
    mu0: float,
    costs: dict[Any, float],
    baseline_margin: float = 1.0,
    shadow_price: float = 0.0,
    margin_floor: float = 0.0,
    sleeping_dog_threshold: float = 0.0,
    control_arm: int = 0,
) -> tuple[int, float, float]:
    """Select an arm in O(K) time using the dual shadow price lambda*.

    Computes ``argmax_t (DeltaPi_{i,t} - lambda* * ExpectedCost_{i,t})`` over
    feasible arms, with control as the zero-value fallback. Negative CATE or
    negative upper-bound arms are strictly suppressed per sleeping-dog rules.

    Args:
        cate_by_arm: Mapping from arm id to predicted CATE.
        mu0: Predicted baseline outcome for the user.
        costs: Mapping from arm id to discount cost rate.
        baseline_margin: Baseline gross margin ``m0``.
        shadow_price: Batch shadow price lambda*.
        margin_floor: Minimum expected profit for non-control arms.
        sleeping_dog_threshold: Optional positive sleeping-dog threshold.
        control_arm: Control arm identifier.

    Returns:
        Tuple ``(assigned_arm, expected_profit, expected_cost)``.
    """
    if margin_floor < 0:
        raise ValueError("margin_floor must be non-negative.")
    cost_map = _normalize_costs(costs)
    control = int(control_arm)
    cost_map.setdefault(control, 0.0)
    threshold = max(0.0, float(sleeping_dog_threshold))

    best_arm = control
    best_profit = 0.0
    best_cost = 0.0
    best_objective = 0.0

    all_arms = set(cost_map) | {_normalize_arm_id(a) for a in cate_by_arm}
    for arm in sorted(all_arms):
        if arm == control:
            continue
        cate = float(cate_by_arm.get(arm, cate_by_arm.get(str(arm), 0.0)))
        if cate < threshold:
            continue
        rate = float(cost_map.get(arm, 0.0))
        exp_cost = max(float(mu0) + cate, 0.0) * rate
        profit = cate * float(baseline_margin) - exp_cost
        if profit <= 0.0 or profit < float(margin_floor):
            continue
        objective = profit - float(shadow_price) * exp_cost
        if objective > best_objective + 1e-12:
            best_objective = objective
            best_arm = arm
            best_profit = profit
            best_cost = exp_cost
    return best_arm, float(best_profit), float(best_cost)
