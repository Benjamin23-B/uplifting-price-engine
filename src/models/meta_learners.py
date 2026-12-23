"""Cross-fitted S-Learner, T-Learner, and X-Learner with LightGBM backend."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from src.models.base import UpliftEstimator, is_binary_target, make_cross_fit_splits


DEFAULT_LGBM_PARAMS: dict[str, Any] = {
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


def _make_outcome_model(params: dict[str, Any], binary: bool) -> Any:
    """Create a LightGBM outcome model appropriate for binary/continuous y.

    Args:
        params: LightGBM parameter dictionary.
        binary: Whether the outcome is binary.

    Returns:
        Unfitted LightGBM classifier or regressor.
    """
    if binary:
        return LGBMClassifier(**params)
    return LGBMRegressor(**params)


def _fit_predict_prob(model: Any, X_fit: np.ndarray, y_fit: np.ndarray, X_pred: np.ndarray, binary: bool) -> np.ndarray:
    """Fit an outcome model and predict expected outcomes.

    Args:
        model: Unfitted LightGBM model.
        X_fit: Training covariates.
        y_fit: Training outcomes.
        X_pred: Prediction covariates.
        binary: Whether the outcome is binary.

    Returns:
        Predicted expected outcomes.
    """
    model.fit(X_fit, y_fit)
    if binary:
        return model.predict_proba(X_pred)[:, 1]
    return model.predict(X_pred)


class SLearner(UpliftEstimator):
    """Cross-fitted S-Learner treating treatment as an input feature."""

    def __init__(self, n_folds: int = 5, seed: int = 42, model_params: dict[str, Any] | None = None) -> None:
        """Initialize the S-Learner.

        Args:
            n_folds: Number of cross-fitting folds (minimum 5).
            seed: Deterministic random seed.
            model_params: Optional LightGBM parameter overrides.
        """
        if n_folds < 5:
            raise ValueError("Mandatory cross-fitting requires at least 5 folds.")
        params = dict(DEFAULT_LGBM_PARAMS)
        if model_params:
            params.update(model_params)
        params["random_state"] = seed
        self.n_folds = n_folds
        self.seed = seed
        self.model_params = params
        self.params = {"n_folds": n_folds, "seed": seed, **{k: v for k, v in params.items() if k != "random_state"}}
        self.models_: list[Any] = []
        self.binary_: bool = False

    def fit(self, X: pd.DataFrame | np.ndarray, treatment: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> "SLearner":
        """Fit cross-fitted S-Learner models.

        Args:
            X: Covariate matrix.
            treatment: Binary treatment indicators.
            y: Observed outcomes.

        Returns:
            Fitted S-Learner.
        """
        X_arr = _as_array(X)
        t_arr = np.asarray(treatment).astype(float).reshape(-1)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        self.binary_ = is_binary_target(y_arr)
        splits = make_cross_fit_splits(X_arr, t_arr, y_arr, self.n_folds, self.seed)
        self.cv_splits_ = splits
        self.models_ = []
        for train_idx, _ in splits:
            X_aug = np.column_stack([X_arr[train_idx], t_arr[train_idx]])
            model = _make_outcome_model(self.model_params, self.binary_)
            model.fit(X_aug, y_arr[train_idx])
            self.models_.append(model)
        return self

    def _predict_one(self, X_arr: np.ndarray, model: Any, arm: float) -> np.ndarray:
        """Predict arm-specific outcome for one fold model.

        Args:
            X_arr: Covariate matrix.
            model: Fitted fold model.
            arm: Treatment value (0 or 1).

        Returns:
            Predicted outcomes for the requested arm.
        """
        X_aug = np.column_stack([X_arr, np.full(len(X_arr), arm, dtype=float)])
        if self.binary_:
            return model.predict_proba(X_aug)[:, 1]
        return model.predict(X_aug)

    def predict_cate(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict CATE as the arm-1 minus arm-0 outcome difference.

        Args:
            X: Covariate matrix.

        Returns:
            Predicted CATE array.
        """
        if not self.models_:
            raise RuntimeError("SLearner must be fitted before prediction.")
        X_arr = _as_array(X)
        preds = [
            self._predict_one(X_arr, model, 1.0) - self._predict_one(X_arr, model, 0.0)
            for model in self.models_
        ]
        return np.mean(preds, axis=0)


class TLearner(UpliftEstimator):
    """Cross-fitted T-Learner with separate outcome models per treatment arm."""

    def __init__(self, n_folds: int = 5, seed: int = 42, model_params: dict[str, Any] | None = None) -> None:
        """Initialize the T-Learner.

        Args:
            n_folds: Number of cross-fitting folds (minimum 5).
            seed: Deterministic random seed.
            model_params: Optional LightGBM parameter overrides.
        """
        if n_folds < 5:
            raise ValueError("Mandatory cross-fitting requires at least 5 folds.")
        params = dict(DEFAULT_LGBM_PARAMS)
        if model_params:
            params.update(model_params)
        params["random_state"] = seed
        self.n_folds = n_folds
        self.seed = seed
        self.model_params = params
        self.params = {"n_folds": n_folds, "seed": seed, **{k: v for k, v in params.items() if k != "random_state"}}
        self.models_: list[tuple[Any, Any]] = []
        self.binary_: bool = False

    def fit(self, X: pd.DataFrame | np.ndarray, treatment: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> "TLearner":
        """Fit cross-fitted arm-specific outcome models.

        Args:
            X: Covariate matrix.
            treatment: Binary treatment indicators.
            y: Observed outcomes.

        Returns:
            Fitted T-Learner.
        """
        X_arr = _as_array(X)
        t_arr = np.asarray(treatment).astype(int).reshape(-1)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        self.binary_ = is_binary_target(y_arr)
        splits = make_cross_fit_splits(X_arr, t_arr, y_arr, self.n_folds, self.seed)
        self.cv_splits_ = splits
        self.models_ = []
        for train_idx, _ in splits:
            X_tr, t_tr, y_tr = X_arr[train_idx], t_arr[train_idx], y_arr[train_idx]
            mu0 = _make_outcome_model(self.model_params, self.binary_)
            mu1 = _make_outcome_model(self.model_params, self.binary_)
            _fit_predict_prob(mu0, X_tr[t_tr == 0], y_tr[t_tr == 0], X_tr[:1], self.binary_)
            _fit_predict_prob(mu1, X_tr[t_tr == 1], y_tr[t_tr == 1], X_tr[:1], self.binary_)
            self.models_.append((mu0, mu1))
        return self

    def _predict_arm(self, X_arr: np.ndarray, model: Any) -> np.ndarray:
        """Predict expected outcome for one fitted arm model.

        Args:
            X_arr: Covariate matrix.
            model: Fitted LightGBM model.

        Returns:
            Predicted outcomes.
        """
        if self.binary_:
            return model.predict_proba(X_arr)[:, 1]
        return model.predict(X_arr)

    def predict_cate(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict CATE as the average fold difference between arm models.

        Args:
            X: Covariate matrix.

        Returns:
            Predicted CATE array.
        """
        if not self.models_:
            raise RuntimeError("TLearner must be fitted before prediction.")
        X_arr = _as_array(X)
        preds = [
            self._predict_arm(X_arr, mu1) - self._predict_arm(X_arr, mu0)
            for mu0, mu1 in self.models_
        ]
        return np.mean(preds, axis=0)


class XLearner(UpliftEstimator):
    """Cross-fitted X-Learner using imputed treatment effects and propensity weighting."""

    def __init__(
        self,
        n_folds: int = 5,
        seed: int = 42,
        model_params: dict[str, Any] | None = None,
        propensity_weighted: bool = False,
    ) -> None:
        """Initialize the X-Learner.

        Args:
            n_folds: Number of cross-fitting folds (minimum 5).
            seed: Deterministic random seed.
            model_params: Optional LightGBM parameter overrides for nuisances.
            propensity_weighted: If True, combine tau0/tau1 with propensity
                weights; otherwise use the standard equal-weight average.
        """
        if n_folds < 5:
            raise ValueError("Mandatory cross-fitting requires at least 5 folds.")
        params = dict(DEFAULT_LGBM_PARAMS)
        if model_params:
            params.update(model_params)
        params["random_state"] = seed
        self.n_folds = n_folds
        self.seed = seed
        self.model_params = params
        self.propensity_weighted = propensity_weighted
        # Regularized effect models reduce variance of imputed-effect regressions.
        self.tau_params = dict(params)
        self.tau_params.update(
            {
                "num_leaves": 7,
                "min_child_samples": 100,
                "n_estimators": 150,
                "learning_rate": 0.03,
            }
        )
        self.params = {"n_folds": n_folds, "seed": seed, **{k: v for k, v in params.items() if k != "random_state"}}
        self.binary_: bool = False
        self.oof_mu0_: np.ndarray | None = None
        self.oof_mu1_: np.ndarray | None = None
        self.oof_propensity_: np.ndarray | None = None
        self.tau0_: Any = None
        self.tau1_: Any = None
        self.propensity_model_: Any = None

    def fit(self, X: pd.DataFrame | np.ndarray, treatment: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> "XLearner":
        """Fit cross-fitted nuisances, imputed effects, and CATE models.

        Nuisance models (mu0, mu1, e) are fitted out-of-fold with stratified
        5-fold splits; the CATE models tau0/tau1 are fitted afterwards on the
        out-of-fold imputed effects, never on the same fold's nuisance fit.

        Args:
            X: Covariate matrix.
            treatment: Binary treatment indicators.
            y: Observed outcomes.

        Returns:
            Fitted X-Learner.
        """
        X_arr = _as_array(X)
        t_arr = np.asarray(treatment).astype(int).reshape(-1)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        self.binary_ = is_binary_target(y_arr)
        splits = make_cross_fit_splits(X_arr, t_arr, y_arr, self.n_folds, self.seed)
        self.cv_splits_ = splits

        n = len(X_arr)
        oof_mu0 = np.zeros(n)
        oof_mu1 = np.zeros(n)
        oof_e = np.zeros(n)
        for train_idx, val_idx in splits:
            X_tr, t_tr, y_tr = X_arr[train_idx], t_arr[train_idx], y_arr[train_idx]
            X_val = X_arr[val_idx]
            mu0 = _make_outcome_model(self.model_params, self.binary_)
            mu1 = _make_outcome_model(self.model_params, self.binary_)
            oof_mu0[val_idx] = _fit_predict_prob(mu0, X_tr[t_tr == 0], y_tr[t_tr == 0], X_val, self.binary_)
            oof_mu1[val_idx] = _fit_predict_prob(mu1, X_tr[t_tr == 1], y_tr[t_tr == 1], X_val, self.binary_)
            e_model = LGBMClassifier(**self.model_params)
            e_model.fit(X_tr, t_tr)
            oof_e[val_idx] = e_model.predict_proba(X_val)[:, 1]

        self.oof_mu0_ = oof_mu0
        self.oof_mu1_ = oof_mu1
        self.oof_propensity_ = oof_e

        d1 = y_arr - oof_mu0
        d0 = oof_mu1 - y_arr
        self.tau1_ = LGBMRegressor(**self.tau_params)
        self.tau1_.fit(X_arr[t_arr == 1], d1[t_arr == 1])
        self.tau0_ = LGBMRegressor(**self.tau_params)
        self.tau0_.fit(X_arr[t_arr == 0], d0[t_arr == 0])

        self.propensity_model_ = LGBMClassifier(**self.model_params)
        self.propensity_model_.fit(X_arr, t_arr)
        return self

    def predict_cate(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict CATE using propensity-weighted combination of effect models.

        Args:
            X: Covariate matrix.

        Returns:
            Predicted CATE array.
        """
        if self.tau0_ is None or self.tau1_ is None:
            raise RuntimeError("XLearner must be fitted before prediction.")
        X_arr = _as_array(X)
        tau0_pred = self.tau0_.predict(X_arr)
        tau1_pred = self.tau1_.predict(X_arr)
        if not self.propensity_weighted:
            return 0.5 * tau0_pred + 0.5 * tau1_pred
        g = np.clip(self.propensity_model_.predict_proba(X_arr)[:, 1], 0.05, 0.95)
        return g * tau0_pred + (1.0 - g) * tau1_pred
