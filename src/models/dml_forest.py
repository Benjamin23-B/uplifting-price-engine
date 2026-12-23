"""Double Machine Learning and CausalForestDML with out-of-fold cross-fitting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML, LinearDML
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.preprocessing import PolynomialFeatures

from src.models.base import UpliftEstimator, make_cross_fit_splits


DEFAULT_NUISANCE_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "random_state": 42,
    "n_jobs": 1,
    "verbosity": -1,
}


def _as_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Convert a feature container to a numeric numpy array.

    Args:
        X: Pandas DataFrame or numpy array.

    Returns:
        Numeric feature array.
    """
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=float)
    return np.asarray(X, dtype=float)


def _nuisance_models(seed: int, n_estimators: int | None = None) -> tuple[LGBMRegressor, LGBMClassifier]:
    """Create deterministic LightGBM nuisance models for DML.

    Args:
        seed: Random seed.
        n_estimators: Optional override for number of boosting rounds.

    Returns:
        Tuple of ``(model_y, model_t)`` estimators.
    """
    params = dict(DEFAULT_NUISANCE_PARAMS)
    params["random_state"] = seed
    if n_estimators is not None:
        params["n_estimators"] = n_estimators
    model_y = LGBMRegressor(objective="binary", **params)
    model_t = LGBMClassifier(**params)
    return model_y, model_t


class LinearDMLUplift(UpliftEstimator):
    """Cross-fitted EconML LinearDML wrapper with stratified folds."""

    def __init__(
        self,
        n_folds: int = 5,
        seed: int = 42,
        n_estimators: int = 200,
        featurizer: Any | None = "poly2",
        model_params: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the LinearDML uplift estimator.

        Args:
            n_folds: Number of stratified cross-fitting folds (minimum 5).
            seed: Deterministic random seed.
            n_estimators: Number of LightGBM boosting rounds for nuisances.
            featurizer: ``"poly2"`` for quadratic features, ``"none"`` for a
                constant-effect linear DML, or a custom sklearn transformer.
            model_params: Optional LightGBM parameter overrides.

        Raises:
            ValueError: If fewer than 5 folds are requested.
        """
        if n_folds < 5:
            raise ValueError("Mandatory cross-fitting requires at least 5 folds.")
        self.n_folds = n_folds
        self.seed = seed
        self.n_estimators = n_estimators
        self.featurizer = featurizer
        self.model_params = dict(model_params or {})
        self.params = {
            "n_folds": n_folds,
            "seed": seed,
            "n_estimators": n_estimators,
            "featurizer": str(featurizer),
        }
        self.estimator_: Any = None
        self.cv_splits_: list[tuple[np.ndarray, np.ndarray]] = []

    def fit(self, X: pd.DataFrame | np.ndarray, treatment: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> "LinearDMLUplift":
        """Fit cross-fitted LinearDML with LightGBM nuisance models.

        Args:
            X: Covariate matrix.
            treatment: Binary treatment indicators.
            y: Observed outcomes.

        Returns:
            Fitted estimator.
        """
        X_arr = _as_array(X)
        t_arr = np.asarray(treatment).astype(int).reshape(-1)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        splits = make_cross_fit_splits(X_arr, t_arr, y_arr, self.n_folds, self.seed)
        self.cv_splits_ = splits

        model_y, model_t = _nuisance_models(self.seed, self.n_estimators)
        if self.model_params:
            for key, value in self.model_params.items():
                if hasattr(model_y, "set_params"):
                    try:
                        model_y.set_params(**{key: value})
                        model_t.set_params(**{key: value})
                    except ValueError:
                        continue

        if self.featurizer == "poly2":
            featurizer: Any = PolynomialFeatures(degree=2, include_bias=False)
        elif self.featurizer in ("none", None):
            featurizer = None
        else:
            featurizer = self.featurizer

        self.estimator_ = LinearDML(
            model_y=model_y,
            model_t=model_t,
            featurizer=featurizer,
            discrete_treatment=True,
            cv=splits,
            random_state=self.seed,
        )
        self.estimator_.fit(y_arr, t_arr, X=X_arr)
        return self

    def predict_cate(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict CATE values using the fitted LinearDML estimator.

        Args:
            X: Covariate matrix.

        Returns:
            Predicted CATE array.
        """
        if self.estimator_ is None:
            raise RuntimeError("LinearDMLUplift must be fitted before prediction.")
        X_arr = _as_array(X)
        return np.asarray(self.estimator_.effect(X_arr), dtype=float).reshape(-1)


# Blueprint alias.
DMLUplift = LinearDMLUplift


class CausalForestUplift(UpliftEstimator):
    """Cross-fitted EconML CausalForestDML wrapper with prediction intervals."""

    def __init__(
        self,
        n_folds: int = 5,
        seed: int = 42,
        n_estimators: int = 300,
        min_samples_leaf: int = 10,
        max_depth: int | None = None,
        n_estimators_nuisance: int = 200,
        inference: bool = True,
        model_params: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the CausalForestDML uplift estimator.

        Args:
            n_folds: Number of stratified cross-fitting folds (minimum 5).
            seed: Deterministic random seed.
            n_estimators: Number of causal forest trees.
            min_samples_leaf: Minimum samples per forest leaf.
            max_depth: Optional maximum tree depth.
            n_estimators_nuisance: Number of LightGBM boosting rounds for nuisances.
            inference: Whether to enable causal forest inference bounds.
            model_params: Optional LightGBM parameter overrides.

        Raises:
            ValueError: If fewer than 5 folds are requested.
        """
        if n_folds < 5:
            raise ValueError("Mandatory cross-fitting requires at least 5 folds.")
        self.n_folds = n_folds
        self.seed = seed
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.n_estimators_nuisance = n_estimators_nuisance
        self.inference = inference
        self.model_params = dict(model_params or {})
        self.params = {
            "n_folds": n_folds,
            "seed": seed,
            "n_estimators": n_estimators,
            "min_samples_leaf": min_samples_leaf,
            "max_depth": max_depth,
            "n_estimators_nuisance": n_estimators_nuisance,
            "inference": inference,
        }
        self.estimator_: Any = None
        self.cv_splits_: list[tuple[np.ndarray, np.ndarray]] = []

    def fit(self, X: pd.DataFrame | np.ndarray, treatment: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> "CausalForestUplift":
        """Fit cross-fitted CausalForestDML with LightGBM nuisance models.

        Args:
            X: Covariate matrix.
            treatment: Binary treatment indicators.
            y: Observed outcomes.

        Returns:
            Fitted estimator.
        """
        X_arr = _as_array(X)
        t_arr = np.asarray(treatment).astype(int).reshape(-1)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        splits = make_cross_fit_splits(X_arr, t_arr, y_arr, self.n_folds, self.seed)
        self.cv_splits_ = splits

        model_y, model_t = _nuisance_models(self.seed, self.n_estimators_nuisance)
        if self.model_params:
            for key, value in self.model_params.items():
                for model in (model_y, model_t):
                    try:
                        model.set_params(**{key: value})
                    except ValueError:
                        continue

        self.estimator_ = CausalForestDML(
            model_y=model_y,
            model_t=model_t,
            discrete_treatment=True,
            cv=splits,
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_depth=self.max_depth,
            inference=self.inference,
            random_state=self.seed,
            n_jobs=1,
        )
        self.estimator_.fit(y_arr, t_arr, X=X_arr)
        return self

    def predict_cate(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict CATE values using the fitted causal forest.

        Args:
            X: Covariate matrix.

        Returns:
            Predicted CATE array.
        """
        if self.estimator_ is None:
            raise RuntimeError("CausalForestUplift must be fitted before prediction.")
        X_arr = _as_array(X)
        return np.asarray(self.estimator_.effect(X_arr), dtype=float).reshape(-1)

    def predict_cate_interval(
        self,
        X: pd.DataFrame | np.ndarray,
        alpha: float = 0.10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return lower and upper confidence bounds for predicted CATE.

        Args:
            X: Covariate matrix.
            alpha: Miscoverage level (default 0.10 for 90% intervals).

        Returns:
            Tuple ``(lower, upper)`` arrays.

        Raises:
            RuntimeError: If the estimator has not been fitted.
        """
        if self.estimator_ is None:
            raise RuntimeError("CausalForestUplift must be fitted before prediction.")
        X_arr = _as_array(X)
        lower, upper = self.estimator_.effect_interval(X_arr, alpha=alpha)
        return np.asarray(lower, dtype=float).reshape(-1), np.asarray(upper, dtype=float).reshape(-1)
