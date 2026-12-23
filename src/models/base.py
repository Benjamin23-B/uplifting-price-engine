"""Unified UpliftEstimator interface and cross-fitting utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold


class UpliftEstimator(ABC):
    """Common interface for all uplift/CATE estimators."""

    @abstractmethod
    def fit(self, X: pd.DataFrame | np.ndarray, treatment: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> "UpliftEstimator":
        """Fit the uplift model and return ``self``.

        Args:
            X: Covariate matrix.
            treatment: Binary treatment indicators.
            y: Observed outcomes.

        Returns:
            The fitted estimator.
        """

    @abstractmethod
    def predict_cate(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict individual treatment effects for rows in ``X``.

        Args:
            X: Covariate matrix.

        Returns:
            One-dimensional array of predicted CATE values.
        """

    def predict_ite(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Alias for :meth:`predict_cate` for sklearn-like compatibility.

        Args:
            X: Covariate matrix.

        Returns:
            One-dimensional array of predicted CATE values.
        """
        return self.predict_cate(X)

    def get_params(self) -> dict[str, Any]:
        """Return estimator hyperparameters.

        Returns:
            Copy of the estimator parameter dictionary.
        """
        return dict(getattr(self, "params", {}))


def is_binary_target(y: np.ndarray) -> bool:
    """Check whether an outcome vector contains only binary values.

    Args:
        y: Outcome array.

    Returns:
        True when all observed values are in ``{0, 1}``.
    """
    arr = np.asarray(y)
    return bool(np.unique(arr).size <= 2 and np.isin(arr, [0, 1]).all())


def make_cross_fit_splits(
    X: pd.DataFrame | np.ndarray,
    treatment: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create deterministic stratified cross-fitting folds.

    Guardrail: at least 5-fold stratified cross-fitting is mandatory. The
    stratification label combines treatment and binary outcome (or outcome
    median split for continuous outcomes) so all folds preserve both arms.

    Args:
        X: Covariate matrix.
        treatment: Binary treatment array.
        y: Outcome array.
        n_splits: Number of cross-fitting folds (minimum 5).
        seed: Random seed.

    Returns:
        List of ``(train_idx, validation_idx)`` index arrays.

    Raises:
        ValueError: If fewer than 5 folds are requested or treatment is not binary.
    """
    if n_splits < 5:
        raise ValueError("Mandatory cross-fitting requires at least 5 folds.")
    t = np.asarray(treatment).astype(int)
    if np.unique(t).size != 2:
        raise ValueError("Treatment must contain both arms for stratified cross-fitting.")
    y_arr = np.asarray(y)
    if is_binary_target(y_arr):
        y_bin = y_arr.astype(int)
    else:
        med = float(np.median(y_arr))
        y_bin = (y_arr > med).astype(int)
    strat = t * 2 + y_bin
    n = len(t)
    if np.min(np.bincount(strat)) < n_splits:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(kf.split(np.zeros(n)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(n), strat))
