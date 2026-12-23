"""Phase 4 gate: uplift metrics, sensitivity, and 5-learner benchmark."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.eval.benchmark import run_benchmark
from src.eval.metrics import auuc, ipw_policy_value, qini_coefficient, uplift_at_k
from src.eval.sensitivity import confounding_stress_test, rosenbaum_bounds
from src.data.synthetic_scm import generate_synthetic_scm

ROOT = Path(__file__).resolve().parents[1]


def _load_config() -> dict:
    return yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())


def test_metrics_rank_perfectly_above_random_and_inverted() -> None:
    """Known synthetic CATE ranking gives higher Qini/AUUC/Uplift@k than inverted."""
    df = generate_synthetic_scm(n_samples=4000, seed=42)
    y = df["outcome"].to_numpy()
    t = df["treatment"].to_numpy()
    true = df["true_cate"].to_numpy()

    good_q, bad_q = qini_coefficient(y, t, true), qini_coefficient(y, t, -true)
    good_a, bad_a = auuc(y, t, true), auuc(y, t, -true)
    good_u, bad_u = uplift_at_k(y, t, true, k=0.20), uplift_at_k(y, t, -true, k=0.20)
    assert good_q > 0 and good_q > bad_q
    assert good_a > 0 and good_a > bad_a
    assert good_u > 0 and good_u > bad_u

    with pytest.raises(ValueError):
        uplift_at_k(y, t, true, k=0.0)
    with pytest.raises(ValueError):
        qini_coefficient(y[:5], t[:4], true[:5])


def test_ipw_policy_value_clips_propensities_and_policy_choices() -> None:
    """IPW value matches manual clipped formula and distinguishes policies."""
    y = np.array([1.0, 0.0, 1.0, 0.0])
    t = np.array([1, 0, 1, 0])
    prop = np.array([0.001, 0.999, 0.001, 0.999])
    always_treat = np.ones(4)
    always_control = np.zeros(4)

    value_treat = ipw_policy_value(y, t, prop, always_treat)
    manual = np.mean(
        np.array([1, 0, 1, 0]) * y / np.clip(prop, 0.05, 0.95)
    )
    assert np.isfinite(value_treat)
    assert np.isclose(value_treat, manual)
    assert value_treat > ipw_policy_value(y, t, prop, always_control)

    with pytest.raises(ValueError):
        ipw_policy_value(y, t, prop, np.array([0, 2, 0, 1]))


def test_sensitivity_bounds_widen_monotonically() -> None:
    """Rosenbaum bounds widen with gamma and collapse at gamma=1."""
    effects = np.array([-0.1, 0.05, 0.15, 0.2, 0.3])
    bounds = rosenbaum_bounds(effects, [1.0, 1.5, 2.0, 3.0])
    assert bounds.shape == (4, 2)
    assert np.isclose(bounds[0, 0], effects.mean())
    assert np.isclose(bounds[0, 1], effects.mean())
    assert np.all(np.diff(bounds[:, 0]) <= 0)
    assert np.all(np.diff(bounds[:, 1]) >= 0)
    low = confounding_stress_test(effects, gamma=1.5)
    high = confounding_stress_test(effects, gamma=3.0)
    assert high["lower_bound"] < low["lower_bound"]
    assert high["upper_bound"] > low["upper_bound"]
    assert low["attenuation_factor"] <= 1.0
    with pytest.raises(ValueError):
        confounding_stress_test(effects, gamma=0.5)


def test_benchmark_generates_summary_for_all_five_learners(tmp_path: Path) -> None:
    """Gate 4: benchmark JSON compares all 5 learners on identical validation splits."""
    cfg = copy.deepcopy(_load_config())
    cfg["data"]["synthetic"]["n_samples"] = 2500
    cfg["model"]["lightgbm"]["n_estimators"] = 80
    cfg["model"]["linear_dml"]["n_estimators"] = 60
    cfg["model"]["causal_forest"]["n_estimators"] = 80
    cfg["model"]["causal_forest"]["min_samples_leaf"] = 20
    df = generate_synthetic_scm(
        n_samples=cfg["data"]["synthetic"]["n_samples"],
        n_features=cfg["data"]["synthetic"]["n_features"],
        seed=cfg["project"]["seed"],
    )
    out = tmp_path / "benchmark_summary.json"
    summary = run_benchmark(df, cfg, output_path=out)

    saved = json.loads(out.read_text())
    assert saved["dataset"]["n_total"] == 2500
    assert saved["split"]["identical_validation_split"] is True
    expected_models = {"SLearner", "TLearner", "XLearner", "LinearDML", "CausalForestDML"}
    assert set(saved["models"].keys()) == expected_models
    assert len(saved["comparison_table"]) == 5
    for name in expected_models:
        m = saved["models"][name]
        assert m["n_train"] == saved["dataset"]["n_train"]
        assert m["n_val"] == saved["dataset"]["n_val"]
        for key in ("qini", "auuc", "uplift_at_20pct", "ipw_policy_value", "cate_rmse", "cate_spearman"):
            assert key in m
            assert np.isfinite(m[key])
    assert "Uplift@20%" in saved["comparison_table"][0]
    assert "IPW Policy Value" in saved["comparison_table"][0]
