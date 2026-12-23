"""Verifies post-treatment features and post-cutoff events are rejected."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import (
    build_point_in_time_features,
    enforce_event_time_cutoff,
    load_criteo,
    validate_feature_timestamps,
    validate_no_post_treatment_features,
)
from src.data.synthetic_scm import generate_synthetic_scm


def test_post_treatment_features_are_rejected() -> None:
    """Known outcome/post-treatment feature names raise ValueError."""
    with pytest.raises(ValueError):
        validate_no_post_treatment_features(["x0", "conversion"])
    with pytest.raises(ValueError):
        validate_no_post_treatment_features(["x0", "exposure"])
    with pytest.raises(ValueError):
        validate_no_post_treatment_features(["x0", "post_visit"])

    df = generate_synthetic_scm(n_samples=100, seed=42)
    with pytest.raises(ValueError):
        build_point_in_time_features(df, feature_cols=["x0", "outcome"])


def test_features_at_or_after_treatment_timestamp_are_rejected() -> None:
    """Feature timestamps equal to or after t_treat raise ValueError."""
    df = generate_synthetic_scm(n_samples=20, seed=42)
    bad = df.copy()
    bad.loc[3, "feature_time"] = bad.loc[3, "t_treat"]
    with pytest.raises(ValueError):
        validate_feature_timestamps(bad["feature_time"], bad["t_treat"])
    with pytest.raises(ValueError):
        build_point_in_time_features(bad)

    df["x0_time"] = df["t_treat"] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError):
        build_point_in_time_features(df)


def test_events_after_cutoff_are_rejected(tmp_path: Path) -> None:
    """Rows at or after the event-time cutoff raise ValueError in loaders."""
    raw = generate_synthetic_scm(n_samples=30, seed=42)
    with pytest.raises(ValueError):
        enforce_event_time_cutoff(raw, "2025-06-01")

    clean = raw[raw["event_time"] < "2025-06-01"]
    enforce_event_time_cutoff(clean, "2025-06-01")

    criteo = pd.DataFrame(
        {
            **{f"f{i}": [0.0, 1.0] for i in range(12)},
            "treatment": [0, 1],
            "conversion": [0, 1],
            "event_time": ["2024-12-31", "2025-01-01"],
        }
    )
    path = tmp_path / "criteo.csv"
    criteo.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_criteo(path, event_time_cutoff="2025-01-01")
