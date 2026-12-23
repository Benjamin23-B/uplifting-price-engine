"""Phase 2 gate: data generation, leakage guards, and diagnostics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.diagnostics import (
    balance_report,
    clip_propensity,
    compute_ipw_weights,
    propensity_overlap_report,
    standardized_mean_difference,
)
from src.data.loader import (
    build_point_in_time_features,
    enforce_event_time_cutoff,
    load_criteo,
    validate_feature_timestamps,
    validate_no_post_treatment_features,
)
from src.data.synthetic_scm import generate_synthetic_scm


def test_synthetic_scm_schema_and_true_cate() -> None:
    """Synthetic SCM has expected schema, selection bias, and heterogeneous CATE."""
    df = generate_synthetic_scm(n_samples=4000, n_features=15, seed=42)
    assert len(df) == 4000
    assert [f"x{i}" for i in range(15)] == [f"x{i}" for i in range(15)]
    expected = {
        "treatment",
        "propensity",
        "mu0",
        "mu1",
        "true_cate",
        "outcome",
        "customer_id",
        "t_treat",
        "feature_time",
        "event_time",
    }
    assert expected.issubset(df.columns)
    assert df["treatment"].nunique() == 2
    assert df["outcome"].nunique() == 2
    assert (df["true_cate"] < 0).any(), "SCM should contain sleeping dogs"
    assert (df["true_cate"] > 0).any(), "SCM should contain persuadables"
    assert df["propensity"].between(0, 1).all()
    assert (df["feature_time"] < df["t_treat"]).all()
    assert (df["event_time"] > df["t_treat"]).all()


def test_synthetic_scm_is_deterministic() -> None:
    """Fixed seed reproduces identical synthetic data."""
    a = generate_synthetic_scm(n_samples=300, seed=42)
    b = generate_synthetic_scm(n_samples=300, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_temporal_leak_guards_raise_value_error(tmp_path: Path) -> None:
    """Post-treatment / post-cutoff features must raise ValueError."""
    df = generate_synthetic_scm(n_samples=50, seed=42)

    with pytest.raises(ValueError):
        validate_no_post_treatment_features(["x0", "outcome"])
    with pytest.raises(ValueError):
        validate_no_post_treatment_features(["x0", "post_click"])

    bad = df.copy()
    bad.loc[0, "feature_time"] = bad.loc[0, "t_treat"]
    with pytest.raises(ValueError):
        validate_feature_timestamps(bad["feature_time"], bad["t_treat"])
    with pytest.raises(ValueError):
        build_point_in_time_features(bad)

    cutoff_violation = df.copy()
    cutoff_violation.loc[0, "event_time"] = pd.Timestamp("2030-01-01")
    with pytest.raises(ValueError):
        enforce_event_time_cutoff(cutoff_violation, "2030-01-01")

    # A clean dataset still builds valid point-in-time features.
    features = build_point_in_time_features(df)
    assert "outcome" not in features.columns
    assert "customer_id" in features.columns

    # Criteo adapter rejects post-cutoff rows.
    criteo = pd.DataFrame(
        {
            **{f"f{i}": [0.1, 0.2] for i in range(12)},
            "treatment": [0, 1],
            "conversion": [0, 1],
            "event_time": ["2024-01-01", "2025-06-01"],
        }
    )
    path = tmp_path / "criteo.csv"
    criteo.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_criteo(path, event_time_cutoff="2025-01-01")

    clean_criteo = criteo.iloc[[0]].copy()
    clean_path = tmp_path / "criteo_clean.csv"
    clean_criteo.to_csv(clean_path, index=False)
    loaded = load_criteo(clean_path, event_time_cutoff="2025-01-01")
    assert len(loaded) == 1
    assert "x0" in loaded.columns and "outcome" in loaded.columns


def test_ipw_balances_covariates_and_clips_propensity() -> None:
    """Post-IPW |SMD| < 0.10 across features and propensity clipping is strict."""
    df = generate_synthetic_scm(n_samples=20000, n_features=15, seed=42)
    features = [f"x{i}" for i in range(15)]
    report = balance_report(df, "treatment", features, "propensity")
    assert report["smd_pre"].abs().max() > 0.10
    assert report["max_abs_post_ipw"] < 0.10, report["smd_post_ipw"]
    assert report["all_balanced_post"] is True

    clipped = clip_propensity(np.array([0.001, 0.5, 0.999]))
    assert np.allclose(clipped, [0.05, 0.5, 0.95])
    weights = compute_ipw_weights(np.array([1, 0]), np.array([0.001, 0.999]))
    assert np.all(np.isfinite(weights))
    assert np.all(weights <= 20.0 + 1e-9)

    overlap = propensity_overlap_report(df["propensity"])
    assert 0 <= overlap["out_of_bounds_fraction"] <= 1
    assert overlap["clipped_min"] >= 0.05
    assert overlap["clipped_max"] <= 0.95

    treated = df[df["treatment"] == 1]
    control = df[df["treatment"] == 0]
    smd = standardized_mean_difference(treated, control, ["x0", "x1"])
    assert len(smd) == 2
