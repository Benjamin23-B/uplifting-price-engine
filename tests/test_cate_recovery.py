"""Verifies CausalForestDML/X-Learner recover true synthetic CATE within tolerance."""

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from src.data.synthetic_scm import generate_synthetic_scm
from src.models.dml_forest import CausalForestUplift
from src.models.meta_learners import SLearner, XLearner


def _fit_and_eval(model, X_tr, T_tr, Y_tr, X_val, true_val):
    """Fit an estimator and return RMSE and Spearman rank correlation."""
    model.fit(X_tr, T_tr, Y_tr)
    pred = model.predict_cate(X_val)
    rmse = float(mean_squared_error(true_val, pred) ** 0.5)
    rho = float(spearmanr(true_val, pred).statistic)
    return rmse, rho


def test_xlearner_and_causal_forest_beat_slearner() -> None:
    """X-Learner and CausalForestDML beat S-Learner with Spearman > 0.75."""
    df = generate_synthetic_scm(n_samples=8000, n_features=15, seed=42)
    features = [f"x{i}" for i in range(15)]
    X = df[features].to_numpy()
    T = df["treatment"].to_numpy()
    Y = df["outcome"].to_numpy()
    true = df["true_cate"].to_numpy()
    strat = T * 2 + Y
    X_tr, X_val, T_tr, _, Y_tr, _, true_tr, true_val = train_test_split(
        X, T, Y, true, test_size=0.25, random_state=42, stratify=strat
    )

    s_rmse, s_rho = _fit_and_eval(SLearner(n_folds=5, seed=42), X_tr, T_tr, Y_tr, X_val, true_val)

    x_model = XLearner(n_folds=5, seed=42)
    x_model.fit(X_tr, T_tr, Y_tr)
    x_pred = x_model.predict_cate(X_val)
    x_rmse = float(mean_squared_error(true_val, x_pred) ** 0.5)
    x_rho = float(spearmanr(true_val, x_pred).statistic)

    cf_model = CausalForestUplift(
        n_folds=5,
        seed=42,
        n_estimators=300,
        min_samples_leaf=10,
        max_depth=None,
        n_estimators_nuisance=200,
        inference=True,
    )
    cf_model.fit(X_tr, T_tr, Y_tr)
    cf_pred = cf_model.predict_cate(X_val)
    cf_rmse = float(mean_squared_error(true_val, cf_pred) ** 0.5)
    cf_rho = float(spearmanr(true_val, cf_pred).statistic)

    assert x_rmse < s_rmse, f"X-Learner RMSE {x_rmse} did not beat S-Learner {s_rmse}"
    assert cf_rmse < s_rmse, f"CausalForest RMSE {cf_rmse} did not beat S-Learner {s_rmse}"
    assert x_rho > 0.75, f"X-Learner Spearman {x_rho} <= 0.75"
    assert cf_rho > 0.75, f"CausalForest Spearman {cf_rho} <= 0.75"
