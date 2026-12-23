"""Phase 3 gate: estimator interfaces, cross-fitting, and calibration."""

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src.data.synthetic_scm import generate_synthetic_scm
from src.models.base import make_cross_fit_splits
from src.models.calibration import (
    calibrate_cate_bins,
    decile_calibration_table,
    empirical_bayes_shrink,
    shrink_variance,
)
from src.models.dml_forest import CausalForestUplift, LinearDMLUplift
from src.models.meta_learners import SLearner, TLearner, XLearner


@pytest.fixture(scope="module")
def small_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a small deterministic synthetic train/validation split."""
    df = generate_synthetic_scm(n_samples=1600, seed=42)
    features = [f"x{i}" for i in range(15)]
    X = df[features].to_numpy()
    T = df["treatment"].to_numpy()
    Y = df["outcome"].to_numpy()
    true = df["true_cate"].to_numpy()
    strat = T * 2 + Y
    X_tr, X_val, T_tr, T_val, Y_tr, Y_val, _, tau_val = train_test_split(
        X, T, Y, true, test_size=0.25, random_state=42, stratify=strat
    )
    return X_tr, X_val, T_tr, T_val, Y_tr, Y_val, tau_val


def test_cross_fit_guardrail_requires_five_folds() -> None:
    """All estimators and helper enforce minimum 5 stratified folds."""
    X = np.random.default_rng(0).normal(size=(100, 3))
    T = np.array([0, 1] * 50)
    Y = np.array([0, 1] * 50)
    with pytest.raises(ValueError):
        make_cross_fit_splits(X, T, Y, n_splits=4)
    with pytest.raises(ValueError):
        SLearner(n_folds=4)
    with pytest.raises(ValueError):
        TLearner(n_folds=4)
    with pytest.raises(ValueError):
        XLearner(n_folds=4)
    with pytest.raises(ValueError):
        LinearDMLUplift(n_folds=4)
    with pytest.raises(ValueError):
        CausalForestUplift(n_folds=4)

    splits = make_cross_fit_splits(X, T, Y, n_splits=5, seed=42)
    assert len(splits) == 5
    all_val = np.concatenate([v for _, v in splits])
    assert sorted(all_val.tolist()) == list(range(100))
    for tr, va in splits:
        assert set(tr).isdisjoint(set(va))
        assert set(T[tr].tolist()) == {0, 1}


def test_meta_learners_fit_predict_and_cross_fit(small_split) -> None:
    """S/T/X learners predict finite CATE and X-Learner uses out-of-fold nuisances."""
    X_tr, X_val, T_tr, _, Y_tr, _, _ = small_split
    for cls in (SLearner, TLearner, XLearner):
        model = cls(n_folds=5, seed=42)
        model.fit(X_tr, T_tr, Y_tr)
        pred = model.predict_cate(X_val)
        assert pred.shape == (len(X_val),)
        assert np.all(np.isfinite(pred))
        assert len(model.cv_splits_) == 5

    xl = XLearner(n_folds=5, seed=42).fit(X_tr, T_tr, Y_tr)
    assert xl.oof_mu0_ is not None and xl.oof_mu1_ is not None
    assert np.all(np.isfinite(xl.oof_propensity_))
    assert xl.tau0_ is not None and xl.tau1_ is not None


def test_dml_estimators_use_stratified_folds_and_interval(small_split) -> None:
    """LinearDML and CausalForestDML fit with 5-fold cross-fitting; CF returns bounds."""
    X_tr, X_val, T_tr, _, Y_tr, _, _ = small_split
    linear = LinearDMLUplift(n_folds=5, seed=42, n_estimators=60)
    linear.fit(X_tr, T_tr, Y_tr)
    assert len(linear.cv_splits_) == 5
    pred_linear = linear.predict_cate(X_val[:25])
    assert pred_linear.shape == (25,)
    assert np.all(np.isfinite(pred_linear))

    cf = CausalForestUplift(
        n_folds=5,
        seed=42,
        n_estimators=60,
        min_samples_leaf=20,
        n_estimators_nuisance=60,
    )
    cf.fit(X_tr, T_tr, Y_tr)
    assert len(cf.cv_splits_) == 5
    pred_cf = cf.predict_cate(X_val[:25])
    lower, upper = cf.predict_cate_interval(X_val[:25], alpha=0.10)
    assert pred_cf.shape == (25,)
    assert lower.shape == upper.shape == (25,)
    assert np.all(lower <= upper + 1e-9)
    assert np.all(np.isfinite(pred_cf))


def test_calibration_and_eb_shrinkage() -> None:
    """Decile calibration returns mapping; shrinkage preserves signs and shrinks."""
    rng = np.random.default_rng(42)
    cate = rng.normal(0, 0.2, size=1000)
    observed = cate + rng.normal(0, 0.05, size=1000)
    calibrated, info = calibrate_cate_bins(cate, observed, n_bins=10)
    assert calibrated.shape == cate.shape
    assert len(info["bin_means"]) == len(info["bin_counts"])
    table = decile_calibration_table(cate, observed, n_bins=10)
    assert {"bin", "count", "mean_predicted_cate", "mean_observed_effect"}.issubset(table.columns)
    assert table["count"].sum() == 1000

    variance = np.abs(rng.normal(0, 0.01, size=1000))
    shrunk = shrink_variance(cate, variance, shrinkage=0.1, prior_variance=0.05)
    assert np.all(np.sign(shrunk) == np.sign(cate))
    assert np.all(np.abs(shrunk) <= np.abs(cate) + 1e-12)
    eb = empirical_bayes_shrink(cate, variance)
    assert np.all(np.sign(eb) == np.sign(cate))
    assert np.all(np.abs(eb) <= np.abs(cate) + 1e-12)
