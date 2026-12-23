"""End-to-end CLI for training, evaluating, optimizing, exporting, and smoke-testing.

Usage:
    python run_pipeline.py
    python run_pipeline.py --config configs/config.yaml --stage data
    python run_pipeline.py --stage benchmark
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier

from src.api.main import create_app, flush_audit_log
from src.data.diagnostics import balance_report, propensity_overlap_report
from src.data.loader import (
    build_point_in_time_features,
    enforce_event_time_cutoff,
    validate_no_post_treatment_features,
)
from src.data.synthetic_scm import generate_synthetic_scm
from src.eval.benchmark import run_benchmark, split_synthetic_dataset
from src.policy.optimizer import allocate_budget


ROOT = Path(__file__).resolve().parent
CATE_SCALES: dict[int, float] = {1: 1.0, 2: 1.5}


def build_parser() -> argparse.ArgumentParser:
    """Build the pipeline CLI argument parser.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description="Run the uplift pricing pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "data", "train", "evaluate", "optimize", "benchmark"],
        default="all",
        help="Pipeline stage to execute.",
    )
    return parser


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate the YAML configuration.

    Args:
        path: Path to config YAML.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
    """
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration not found: {cfg_path}")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _resolve(path_like: str | Path) -> Path:
    """Resolve a project-relative path to an absolute path.

    Args:
        path_like: Absolute or project-relative path.

    Returns:
        Absolute path anchored at the project root when relative.
    """
    path = Path(path_like)
    return path if path.is_absolute() else ROOT / path


def _set_seeds(seed: int) -> None:
    """Set deterministic random seeds across Python and NumPy.

    Args:
        seed: Random seed.
    """
    random.seed(seed)
    np.random.seed(seed)


def prepare_data(config: dict[str, Any]) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Generate synthetic data, enforce guards, and run diagnostics.

    Args:
        config: Parsed configuration dictionary.

    Returns:
        Tuple of dataset, feature names, and serializable diagnostics.
    """
    seed = int(config["project"]["seed"])
    synth = config["data"]["synthetic"]
    df = generate_synthetic_scm(
        n_samples=int(synth["n_samples"]),
        n_features=int(synth["n_features"]),
        seed=seed,
    )
    feature_cols = [f"x{i}" for i in range(int(synth["n_features"]))]
    validate_no_post_treatment_features(feature_cols)
    cutoff = config["data"].get("event_time_cutoff")
    if cutoff is not None:
        enforce_event_time_cutoff(df, cutoff)
    build_point_in_time_features(df, feature_cols=feature_cols)

    propensity_cfg = config["propensity"]
    balance = balance_report(
        df,
        "treatment",
        feature_cols,
        "propensity",
        clip_min=float(propensity_cfg["clip_min"]),
        clip_max=float(propensity_cfg["clip_max"]),
    )
    overlap = propensity_overlap_report(
        df["propensity"],
        clip_min=float(propensity_cfg["clip_min"]),
        clip_max=float(propensity_cfg["clip_max"]),
    )
    diagnostics: dict[str, Any] = {
        "n_samples": int(len(df)),
        "n_features": len(feature_cols),
        "treatment_rate": float(df["treatment"].mean()),
        "outcome_rate": float(df["outcome"].mean()),
        "mean_true_cate": float(df["true_cate"].mean()),
        "share_sleeping_dogs": float((df["true_cate"] < 0).mean()),
        "smd_pre": {k: float(v) for k, v in balance["smd_pre"].items()},
        "smd_post_ipw": {k: float(v) for k, v in balance["smd_post_ipw"].items()},
        "max_abs_smd_pre": float(balance["max_abs_pre"]),
        "max_abs_smd_post_ipw": float(balance["max_abs_post_ipw"]),
        "all_balanced_post_ipw": bool(balance["all_balanced_post"]),
        "propensity_overlap": overlap,
    }

    processed_dir = _resolve(config["paths"]["processed_data_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    processed_cols = [
        "customer_id",
        *feature_cols,
        "treatment",
        "outcome",
        "propensity",
        "mu0",
        "true_cate",
    ]
    df[processed_cols].to_parquet(processed_dir / "synthetic_features.parquet", index=False)

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "data_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    return df, feature_cols, diagnostics


def fit_baseline_mu0_model(
    split: dict[str, np.ndarray],
    config: dict[str, Any],
) -> LGBMClassifier:
    """Fit a control-arm baseline outcome model for mu0 estimates.

    Args:
        split: Train/validation/test split dictionary.
        config: Parsed configuration dictionary.

    Returns:
        Fitted LightGBM classifier on control observations.
    """
    params = dict(config["model"]["lightgbm"])
    params["random_state"] = int(config["model"]["random_state"])
    model = LGBMClassifier(**params)
    X_tr = split["X_train"]
    T_tr = split["T_train"]
    Y_tr = split["Y_train"]
    model.fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])
    return model


def predict_mu0(model: Any, X: np.ndarray) -> np.ndarray:
    """Predict baseline outcomes using a fitted classifier or regressor.

    Args:
        model: Fitted baseline model.
        X: Covariate matrix.

    Returns:
        Baseline outcome predictions.
    """
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    return np.asarray(model.predict(X)).reshape(-1)


def build_policy_candidates(
    model: Any,
    X: np.ndarray,
    mu0: np.ndarray,
    user_ids: list[str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[int, float]]:
    """Build multi-arm policy candidates from binary CATE predictions.

    Args:
        model: Fitted uplift estimator.
        X: Evaluation covariates.
        mu0: Predicted baseline outcomes.
        user_ids: User identifiers for deterministic holdout routing.
        config: Parsed configuration dictionary.

    Returns:
        Tuple of long-format candidates DataFrame and arm cost mapping.
    """
    tau = np.asarray(model.predict_cate(X), dtype=float).reshape(-1)
    rows: list[pd.DataFrame] = []
    costs: dict[int, float] = {}
    for arm in config["treatments"]["arms"]:
        arm_id = int(arm["id"])
        costs[arm_id] = float(arm["cost"])
        if arm_id == 0:
            continue
        scale = CATE_SCALES.get(arm_id, 1.0)
        arm_cate = tau * scale
        rows.append(
            pd.DataFrame(
                {
                    "user_id": user_ids,
                    "arm": arm_id,
                    "cate": arm_cate,
                    "mu0": mu0,
                    "ucb": arm_cate + 0.05,
                }
            )
        )
    candidates = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return candidates, costs


def run_policy_stage(
    best_name: str,
    best_model: Any,
    split: dict[str, np.ndarray],
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run out-of-sample policy allocation and build the serving artifact.

    Args:
        best_name: Selected model name.
        best_model: Fitted best uplift model.
        split: Train/validation/test split dictionary.
        config: Parsed configuration dictionary.

    Returns:
        Tuple of policy summary dictionary and model artifact dictionary.
    """
    baseline_model = fit_baseline_mu0_model(split, config)
    X_test = split["X_test"]
    mu0_test = predict_mu0(baseline_model, X_test)
    user_ids = [f"test_user_{i:05d}" for i in range(len(X_test))]
    candidates, costs = build_policy_candidates(best_model, X_test, mu0_test, user_ids, config)

    policy_cfg = config["policy"]
    alloc = allocate_budget(
        candidates,
        costs=costs,
        budget=float(policy_cfg["budget"]),
        margin_floor=float(policy_cfg["margin_floor"]),
        baseline_margin=float(policy_cfg["baseline_margin"]),
        holdout_fraction=float(config["treatments"]["global_holdout_fraction"]),
        sleeping_dog_threshold=float(policy_cfg["sleeping_dog_threshold"]),
    )
    active = alloc[alloc["assigned_arm"] != 0]
    negative_cate_assignments = int((active["cate"] < 0).sum())
    margin_violations = int((active["expected_profit"] < float(policy_cfg["margin_floor"]) - 1e-9).sum())
    arm_counts = {
        str(int(k)): int(v) for k, v in alloc["assigned_arm"].value_counts().sort_index().items()
    }
    policy_summary: dict[str, Any] = {
        "model_used": best_name,
        "evaluation_split": "test",
        "n_users": int(len(alloc)),
        "budget": float(policy_cfg["budget"]),
        "total_expected_cost": float(alloc["expected_cost"].sum()),
        "budget_utilization": float(alloc["expected_cost"].sum() / max(float(policy_cfg["budget"]), 1e-12)),
        "total_expected_profit": float(alloc["expected_profit"].sum()),
        "shadow_price": float(alloc.attrs["shadow_price"]),
        "margin_floor": float(policy_cfg["margin_floor"]),
        "sleeping_dog_threshold": float(policy_cfg["sleeping_dog_threshold"]),
        "holdout_fraction": float(config["treatments"]["global_holdout_fraction"]),
        "holdout_count": int(alloc["is_holdout"].sum()),
        "arm_counts": arm_counts,
        "negative_cate_assignments": negative_cate_assignments,
        "margin_floor_violations": margin_violations,
    }

    artifact: dict[str, Any] = {
        "model": best_model,
        "mu0_model": baseline_model,
        "model_name": best_name,
        "model_version": "0.1.0",
        "feature_names": [f"x{i}" for i in range(int(config["data"]["synthetic"]["n_features"]))],
        "shadow_price": float(alloc.attrs["shadow_price"]),
        "costs": {str(k): float(v) for k, v in costs.items()},
        "cate_scales": {str(k): float(v) for k, v in CATE_SCALES.items()},
        "arms": config["treatments"]["arms"],
        "baseline_margin": float(policy_cfg["baseline_margin"]),
        "margin_floor": float(policy_cfg["margin_floor"]),
        "sleeping_dog_threshold": float(policy_cfg["sleeping_dog_threshold"]),
        "holdout_fraction": float(config["treatments"]["global_holdout_fraction"]),
        "dual_threshold": dict(policy_cfg.get("dual_threshold", {})),
        "default_mu0": float(np.mean(mu0_test)),
    }
    return policy_summary, artifact


def run_api_smoke_test(
    artifact: dict[str, Any],
    config: dict[str, Any],
    sample_features: dict[str, float],
    audit_path: Path,
    artifact_path: Path | None = None,
) -> dict[str, Any]:
    """Run an in-process FastAPI smoke test against the exported artifact.

    Args:
        artifact: Model artifact dictionary.
        config: Parsed configuration dictionary.
        sample_features: Single customer feature mapping.
        audit_path: Path to flush audit records.
        artifact_path: Optional exported artifact path to load from disk.

    Returns:
        Dictionary describing smoke-test results.
    """
    from fastapi.testclient import TestClient

    app = create_app(
        artifact=None if artifact_path is not None else artifact,
        config=config,
        artifact_path=artifact_path,
    )
    with TestClient(app) as client:
        health = client.get("/health")
        pred = client.post(
            "/predict-offer",
            json={"request_id": "pipeline-smoke", "user_id": "smoke_user_001", "features": sample_features},
        )
        metrics = client.get("/metrics")
    if health.status_code != 200 or not health.json().get("model_loaded"):
        raise RuntimeError(f"API health smoke test failed: {health.status_code} {health.text}")
    if pred.status_code != 200:
        raise RuntimeError(f"API predict smoke test failed: {pred.status_code} {pred.text}")
    if metrics.status_code != 200:
        raise RuntimeError(f"API metrics smoke test failed: {metrics.status_code} {metrics.text}")
    audit_file = flush_audit_log(app, audit_path)
    return {
        "health": health.json(),
        "prediction": pred.json(),
        "metrics": metrics.json(),
        "audit_log_path": str(audit_file),
    }


def print_comparison_table(summary: dict[str, Any]) -> None:
    """Print the final model comparison table to stdout.

    Args:
        summary: Benchmark summary dictionary.
    """
    table = pd.DataFrame(summary["comparison_table"])
    display_cols = [
        "model",
        "Qini",
        "AUUC",
        "Uplift@20%",
        "IPW Policy Value",
        "CATE RMSE",
        "CATE Spearman",
    ]
    display_cols = [c for c in display_cols if c in table.columns]
    print("\nFinal Model Comparison Table (identical validation split)")
    print(table[display_cols].to_string(index=False))


def run_pipeline(config_path: Path | str, stage: str = "all") -> dict[str, Any] | None:
    """Execute the end-to-end uplift pricing pipeline.

    Args:
        config_path: Path to YAML configuration.
        stage: Stage selector.

    Returns:
        Benchmark summary dictionary for benchmark/full stages, else None.
    """
    config = load_config(Path(config_path))
    seed = int(config["project"]["seed"])
    _set_seeds(seed)

    df, feature_cols, diagnostics = prepare_data(config)
    print(
        f"Prepared synthetic data: n={len(df)}, features={len(feature_cols)}, "
        f"max|SMD| pre={diagnostics['max_abs_smd_pre']:.3f}, "
        f"post-IPW={diagnostics['max_abs_smd_post_ipw']:.3f}"
    )
    if stage == "data":
        print(f"Data diagnostics saved to {ROOT / 'reports' / 'data_diagnostics.json'}")
        return None

    benchmark_path = _resolve(config["paths"]["benchmark_path"])
    if stage in ("benchmark", "evaluate"):
        summary = run_benchmark(df, config, output_path=benchmark_path, feature_cols=feature_cols)
        print_comparison_table(summary)
        print(f"Benchmark summary saved to {benchmark_path}")
        return summary

    summary, fitted_models = run_benchmark(
        df,
        config,
        output_path=benchmark_path,
        feature_cols=feature_cols,
        return_estimators=True,
    )
    best_name = max(summary["models"], key=lambda name: summary["models"][name]["qini"])
    best_model = fitted_models[best_name]
    print(f"Selected best model by Qini: {best_name}")

    split = split_synthetic_dataset(df, feature_cols, config)
    policy_summary, artifact = run_policy_stage(best_name, best_model, split, config)

    model_path = _resolve(config["paths"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    sample_features = {
        name: float(value)
        for name, value in zip(feature_cols, split["X_test"][0].tolist())
    }
    audit_path = _resolve(config["paths"].get("audit_path", "reports/audit_log.parquet"))
    smoke = run_api_smoke_test(
        artifact, config, sample_features, audit_path, artifact_path=model_path
    )
    policy_summary["smoke_test_passed"] = True
    policy_summary["smoke_test"] = smoke
    policy_summary["model_artifact_path"] = str(model_path)

    policy_path = _resolve(config["paths"]["policy_path"])
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_path.write_text(json.dumps(policy_summary, indent=2), encoding="utf-8")

    print_comparison_table(summary)
    print(f"Benchmark summary saved to {benchmark_path}")
    print(f"Policy summary saved to {policy_path}")
    print(f"Model artifact saved to {model_path}")
    print(
        f"Policy allocation: spend={policy_summary['total_expected_cost']:.4f} / "
        f"budget={policy_summary['budget']:.2f}, shadow_price={policy_summary['shadow_price']:.4f}, "
        f"expected_profit={policy_summary['total_expected_profit']:.4f}, "
        f"negative_cate_assignments={policy_summary['negative_cate_assignments']}"
    )
    print("API smoke test passed.")
    return summary


def main() -> int:
    """CLI entrypoint.

    Returns:
        Process exit code (0 on success).
    """
    args = build_parser().parse_args()
    run_pipeline(args.config, args.stage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
