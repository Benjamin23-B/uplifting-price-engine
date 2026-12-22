"""Multi-arm knapsack / Lagrangian dual budget allocator."""

from __future__ import annotations

import numpy as np
import pandas as pd


def allocate_budget(
    scores: pd.DataFrame,
    costs: dict[str, float],
    budget: float,
    margin_floor: float = 0.0,
) -> pd.DataFrame:
    """Assign at most one treatment arm per customer under budget and margin constraints.

    `scores` should contain per-customer, per-arm predicted uplift/margin columns.
    Returns an allocation table with chosen arm and expected spend per customer.
    """
    raise NotImplementedError("Implement budget-constrained multi-arm allocation.")
