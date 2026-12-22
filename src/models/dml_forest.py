"""Double Machine Learning and CausalForestDML with out-of-fold cross-fitting."""

from __future__ import annotations

from src.models.base import UpliftEstimator


class DMLUplift(UpliftEstimator):
    """Double ML estimator with cross-fitted nuisance models."""

    def __init__(self, n_folds: int = 5, seed: int = 42) -> None:
        self.params = {"n_folds": n_folds, "seed": seed}

    def fit(self, X, treatment, y):
        raise NotImplementedError

    def predict_ite(self, X):
        raise NotImplementedError


class CausalForestUplift(UpliftEstimator):
    """EconML CausalForestDML wrapper with out-of-fold cross-fitting."""

    def __init__(self, n_folds: int = 5, seed: int = 42) -> None:
        self.params = {"n_folds": n_folds, "seed": seed}

    def fit(self, X, treatment, y):
        raise NotImplementedError

    def predict_ite(self, X):
        raise NotImplementedError
