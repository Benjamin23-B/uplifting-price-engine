"""Benchmark all five uplift learners on identical train/validation splits."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from src.eval.metrics import auuc, ipw_policy_value, qini_coefficient, uplift_at_k
from src.models.dml_forest import CausalForestUplift, LinearDMLUplift
from src.models.meta_learners import SLearner, TLearner, XLearner


def split_synthetic_dataset(
    df: pd.DataFrame,
    feature_cols: list[str],
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Create deterministic stratified train/validation/test splits.

    Args:
        df: Synthetic dataset with treatment, outcome, propensity, and true_cate.
        feature_cols: Covariate column names.
        config: Parsed YAML configuration.

    Returns:
        Dictionary of numpy arrays with train/val/test covariates and targets.
    """
    seed = int(config["project"]["seed"])
    test_size = float(config["experiment"]["test_size"])
    val_size = float(config["experiment"]["validation_size"])
    X = df[feature_cols].to_numpy(dtype=float)
    T = df["treatment"].to_numpy(dtype=int)
    Y = df["outcome"].to_numpy(dtype=int)
    true_cate = df["true_cate"].to_numpy(dtype=float)
    propensity = df["propensity"].to_numpy(dtype=float)
    strat = T * 2 + Y

    X_tv, X_test, T_tv, T_test, Y_tv, Y_test, tau_tv, tau_test, p_tv, p_test = train_test_split(
        X, T, Y, true_cate, propensity, test_size=test_size, random_state=seed, stratify=strat
    )
    val_fraction_of_tv = val_size / (1.0 - test_size)
    strat_tv = T_tv * 2 + Y_tv
    X_tr, X_val, T_tr, T_val, Y_tr, Y_val, tau_tr, tau_val, p_tr, p_val = train_test_split(
        X_tv,
        T_tv,
        Y_tv,
        tau_tv,
        p_tv,
        test_size=val_fraction_of_tv,
        random_state=seed,
        stratify=strat_tv,
    )
    return {
        "X_train": X_tr,
        "T_train": T_tr,
        "Y_train": Y_tr,
        "tau_train": tau_tr,
        "p_train": p_tr,
        "X_val": X_val,
        "T_val": T_val,
        "Y_val": Y_val,
        "tau_val": tau_val,
        "p_val": p_val,
        "X_test": X_test,
        "T_test": T_test,
        "Y_test": Y_test,
        "tau_test": tau_test,
        "p_test": p_test,
    }


def _lightgbm_params(config: dict[str, Any]) -> dict[str, Any]:
    """Extract LightGBM parameters from configuration.

    Args:
        config: Parsed YAML configuration.

    Returns:
        LightGBM parameter dictionary with deterministic seed.
    """
    params = dict(config["model"]["lightgbm"])
    params["random_state"] = int(config["model"]["random_state"])
    return params


def build_estimators(config: dict[str, Any]) -> dict[str, Any]:
    """Instantiate the five benchmark uplift estimators.

    Args:
        config: Parsed YAML configuration.

    Returns:
        Ordered mapping of model name to unfitted estimator.
    """
    seed = int(config["model"]["random_state"])
    n_folds = int(config["model"]["n_folds"])
    lgbm = _lightgbm_params(config)
    lin_cfg = config["model"]["linear_dml"]
    cf_cfg = config["model"]["causal_forest"]
    return {
        "SLearner": SLearner(n_folds=n_folds, seed=seed, model_params=lgbm),
        "TLearner": TLearner(n_folds=n_folds, seed=seed, model_params=lgbm),
        "XLearner": XLearner(n_folds=n_folds, seed=seed, model_params=lgbm),
        "LinearDML": LinearDMLUplift(
            n_folds=n_folds,
            seed=seed,
            n_estimators=int(lin_cfg["n_estimators"]),
            model_params=lgbm,
        ),
        "CausalForestDML": CausalForestUplift(
            n_folds=n_folds,
            seed=seed,
            n_estimators=int(cf_cfg["n_estimators"]),
            min_samples_leaf=int(cf_cfg["min_samples_leaf"]),
            max_depth=cf_cfg.get("max_depth"),
            n_estimators_nuisance=int(lin_cfg["n_estimators"]),
            inference=bool(cf_cfg.get("inference", True)),
            model_params=lgbm,
        ),
    }


def evaluate_estimator(
    name: str,
    estimator: Any,
    split: dict[str, np.ndarray],
    config: dict[str, Any],
    treatment_cost: float = 0.10,
    fit: bool = True,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit one estimator and compute uplift metrics on the validation split.

    Args:
        name: Estimator display name.
        estimator: Uplift estimator (unfitted when ``fit`` is True).
        split: Output of :func:`split_synthetic_dataset`.
        config: Parsed YAML configuration.
        treatment_cost: Cost per treated user for net-margin IPW value.
        fit: Whether to fit the estimator on the training split first.

    Returns:
        Tuple of metrics dictionary and validation CATE predictions.
    """
    start = time.perf_counter()
    if fit:
        estimator.fit(split["X_train"], split["T_train"], split["Y_train"])
    fit_seconds = time.perf_counter() - start
    pred = estimator.predict_cate(split["X_val"])

    k_primary = float(config["evaluation"]["primary_uplift_k"])
    y_val, t_val = split["Y_val"], split["T_val"]
    policy = (pred > 0.0).astype(int)
    rho = float(spearmanr(split["tau_val"], pred).statistic)
    rmse = float(mean_squared_error(split["tau_val"], pred) ** 0.5)
    metrics = {
        "qini": float(qini_coefficient(y_val, t_val, pred)),
        "auuc": float(auuc(y_val, t_val, pred)),
        f"uplift_at_{int(round(k_primary * 100))}pct": float(
            uplift_at_k(y_val, t_val, pred, k=k_primary)
        ),
        "ipw_policy_value": float(
            ipw_policy_value(
                y_val,
                t_val,
                split["p_val"],
                policy,
                cost_per_treatment=treatment_cost,
            )
        ),
        "cate_rmse": rmse,
        "cate_spearman": rho,
        "fit_seconds": float(fit_seconds),
        "n_train": int(len(split["X_train"])),
        "n_val": int(len(split["X_val"])),
        "positive_assignment_rate": float(np.mean(policy)),
    }
    return metrics, pred


def run_benchmark(
    df: pd.DataFrame,
    config: dict[str, Any],
    output_path: Path | str | None = None,
    feature_cols: list[str] | None = None,
    return_estimators: bool = False,
) -> Any:
    """Run all five learners on identical splits and write benchmark JSON.

    Args:
        df: Synthetic dataset with ground-truth CATE.
        config: Parsed YAML configuration.
        output_path: Destination JSON path. Defaults to config's benchmark path.
        feature_cols: Optional subset of feature columns.
        return_estimators: If True, return ``(summary, fitted_estimators)``.

    Returns:
        Benchmark summary dictionary, or tuple of summary and fitted estimator
        mapping when ``return_estimators`` is True.
    """
    if feature_cols is None:
        feature_cols = [f"x{i}" for i in range(int(config["data"]["synthetic"]["n_features"]))]

    np.random.seed(int(config["project"]["seed"]))
    split = split_synthetic_dataset(df, feature_cols, config)
    estimators = build_estimators(config)
    arms = config["treatments"]["arms"]
    treatment_cost = 0.0
    for arm in arms:
        if str(arm["id"]) == "1":
            treatment_cost = float(arm["cost"])

    results: dict[str, Any] = {}
    fitted_estimators: dict[str, Any] = {}
    for name, estimator in estimators.items():
        metrics, _ = evaluate_estimator(name, estimator, split, config, treatment_cost=treatment_cost)
        results[name] = metrics
        fitted_estimators[name] = estimator

    k_primary = int(round(float(config["evaluation"]["primary_uplift_k"]) * 100))
    uplift_key = f"uplift_at_{k_primary}pct"
    table = []
    for name, metrics in results.items():
        table.append(
            {
                "model": name,
                "Qini": round(metrics["qini"], 6),
                "AUUC": round(metrics["auuc"], 6),
                f"Uplift@{k_primary}%": round(metrics[uplift_key], 6),
                "IPW Policy Value": round(metrics["ipw_policy_value"], 6),
                "CATE RMSE": round(metrics["cate_rmse"], 6),
                "CATE Spearman": round(metrics["cate_spearman"], 6),
                "Fit Seconds": round(metrics["fit_seconds"], 3),
            }
        )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": str(config["data"]["source"]),
            "n_total": int(len(df)),
            "n_train": int(len(split["X_train"])),
            "n_val": int(len(split["X_val"])),
            "n_test": int(len(split["X_test"])),
            "n_features": len(feature_cols),
            "features": feature_cols,
            "seed": int(config["project"]["seed"]),
        },
        "split": {
            "strategy": "stratified on treatment x outcome",
            "test_size": float(config["experiment"]["test_size"]),
            "validation_size": float(config["experiment"]["validation_size"]),
            "identical_validation_split": True,
            "n_validation": int(len(split["X_val"])),
        },
        "metrics": {
            "primary_uplift_k": float(config["evaluation"]["primary_uplift_k"]),
            "uplift_at_k_column": f"Uplift@{k_primary}%",
            "treatment_cost_for_ipw": treatment_cost,
        },
        "models": results,
        "comparison_table": table,
    }

    if output_path is None:
        output_path = config["paths"]["benchmark_path"]
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if return_estimators:
        return summary, fitted_estimators
    return summary
