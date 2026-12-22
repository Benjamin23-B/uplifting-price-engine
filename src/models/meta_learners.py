"""S-Learner, T-Learner, and X-Learner implementations with LightGBM backend."""

from __future__ import annotations

from src.models.base import UpliftEstimator


class SLearner(UpliftEstimator):
    """Single-model learner treating treatment as an input feature."""

    def fit(self, X, treatment, y):
        raise NotImplementedError

    def predict_ite(self, X):
        raise NotImplementedError


class TLearner(UpliftEstimator):
    """Two-model learner fitting separate outcome models per arm."""

    def fit(self, X, treatment, y):
        raise NotImplementedError

    def predict_ite(self, X):
        raise NotImplementedError


class XLearner(UpliftEstimator):
    """Cross-learner using imputed treatment effects and propensity weighting."""

    def fit(self, X, treatment, y):
        raise NotImplementedError

    def predict_ite(self, X):
        raise NotImplementedError
