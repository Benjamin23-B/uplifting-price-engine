"""Margin floors, sleeping-dog suppression, and global holdout routing."""

from __future__ import annotations

import numpy as np
import pandas as pd


def apply_guardrails(
    candidates: pd.DataFrame,
    margin_floor: float,
    sleeping_dog_threshold: float,
    holdout_fraction: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Filter treatment candidates using margin floor, sleeping-dog rule, and holdout.

    Returns the candidate table with a `routed_to_holdout` boolean and `eligible` flag.
    """
    raise NotImplementedError("Implement policy guardrails.")
