"""Unified UpliftEstimator interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class UpliftEstimator(ABC):
    """Common interface for all uplift/CATE estimators."""

    @abstractmethod
    def fit(self, X: pd.DataFrame, treatment: pd.Series, y: pd.Series) -> "UpliftEstimator":
        """Fit the uplift model and return self."""

    @abstractmethod
    def predict_ite(self, X: pd.DataFrame) -> np.ndarray:
        """Predict individual treatment effects for rows in X."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Alias for predict_ite for sklearn-like compatibility."""
        return self.predict_ite(X)

    def get_params(self) -> dict[str, Any]:
        """Return estimator hyperparameters."""
        return dict(getattr(self, "params", {}))
