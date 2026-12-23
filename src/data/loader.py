"""Dataset loaders with strict temporal cutoff and leakage enforcement."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


POST_TREATMENT_COLUMNS = {
    "outcome",
    "conversion",
    "visit",
    "spend",
    "exposure",
    "post_click",
    "post_purchase",
    "mu0",
    "mu1",
    "true_cate",
    "propensity",
}


def validate_no_post_treatment_features(feature_names: Iterable[str]) -> None:
    """Reject any post-treatment or target-derived feature names.

    Args:
        feature_names: Feature names intended for modeling.

    Raises:
        ValueError: If any feature is a known post-treatment column or has a
            ``post_`` prefix.
    """
    forbidden = sorted(
        str(name)
        for name in feature_names
        if str(name) in POST_TREATMENT_COLUMNS or str(name).lower().startswith("post_")
    )
    if forbidden:
        raise ValueError(f"Post-treatment features are not allowed: {forbidden}")


def enforce_event_time_cutoff(
    df: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    event_time_col: str = "event_time",
) -> pd.DataFrame:
    """Validate that all rows occur strictly before an event-time cutoff.

    Args:
        df: Input DataFrame.
        cutoff: Exclusive maximum allowed timestamp.
        event_time_col: Timestamp column to validate.

    Returns:
        The validated DataFrame.

    Raises:
        ValueError: If the column is missing or any timestamp is at/after cutoff.
    """
    if event_time_col not in df.columns:
        raise ValueError(f"Missing event-time column: {event_time_col}")
    cutoff_ts = pd.Timestamp(cutoff)
    times = pd.to_datetime(df[event_time_col])
    violations = int((times >= cutoff_ts).sum())
    if violations:
        raise ValueError(
            f"Temporal cutoff violation: {violations} row(s) at or after {cutoff_ts.isoformat()}."
        )
    return df


def validate_feature_timestamps(
    feature_timestamps: pd.Series | np.ndarray,
    treatment_timestamps: pd.Series | np.ndarray,
) -> None:
    """Reject features generated at or after each row's treatment timestamp.

    Args:
        feature_timestamps: Timestamp per row when features were generated.
        treatment_timestamps: Timestamp per row of treatment assignment.

    Raises:
        ValueError: If lengths differ or any feature timestamp >= treatment timestamp.
    """
    feat = pd.to_datetime(pd.Series(feature_timestamps).reset_index(drop=True))
    treat = pd.to_datetime(pd.Series(treatment_timestamps).reset_index(drop=True))
    if len(feat) != len(treat):
        raise ValueError("Feature and treatment timestamp lengths differ.")
    violations = int((feat >= treat).sum())
    if violations:
        raise ValueError(
            f"Leakage guard triggered: {violations} feature row(s) generated at/after t_treat."
        )


def build_point_in_time_features(
    raw: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    treatment_time_col: str = "t_treat",
    feature_time_col: str = "feature_time",
) -> pd.DataFrame:
    """Build point-in-time features while enforcing causal leakage guards.

    Args:
        raw: Raw input DataFrame.
        feature_cols: Feature columns to keep. Defaults to ``x*`` columns.
        treatment_time_col: Column containing treatment timestamps.
        feature_time_col: Column containing feature generation timestamps.

    Returns:
        DataFrame containing only the selected point-in-time features.

    Raises:
        ValueError: If post-treatment features are requested or any feature
            timestamp is at/after the treatment timestamp.
    """
    if feature_cols is None:
        feature_cols = [c for c in raw.columns if str(c).startswith("x")]
    feature_cols = list(feature_cols)
    validate_no_post_treatment_features(feature_cols)
    missing = [c for c in feature_cols if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    if feature_time_col in raw.columns and treatment_time_col in raw.columns:
        validate_feature_timestamps(raw[feature_time_col], raw[treatment_time_col])
    elif feature_time_col in raw.columns or treatment_time_col in raw.columns:
        raise ValueError(
            f"Both '{treatment_time_col}' and '{feature_time_col}' are required for temporal validation."
        )

    for col in feature_cols:
        per_feature_time = f"{col}_time"
        if per_feature_time in raw.columns:
            validate_feature_timestamps(raw[per_feature_time], raw[treatment_time_col])

    if "customer_id" in raw.columns:
        return raw[["customer_id", *feature_cols]].copy()
    return raw[feature_cols].copy()


def _read_table(path: Path) -> pd.DataFrame:
    """Read a CSV or Parquet file.

    Args:
        path: Path to CSV or Parquet data.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is unsupported.
    """
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported data format: {suffix}")


def load_criteo(
    path: Path | str,
    event_time_cutoff: str | pd.Timestamp | None = None,
    event_time_col: str = "event_time",
) -> pd.DataFrame:
    """Load Criteo uplift data and adapt it to the canonical schema.

    Args:
        path: Path to Criteo CSV or Parquet file.
        event_time_cutoff: Optional exclusive event-time cutoff.
        event_time_col: Name of timestamp column if present.

    Returns:
        DataFrame with canonical ``customer_id``, ``x0..x11``, ``treatment``,
        and ``outcome`` columns.

    Raises:
        ValueError: If required Criteo columns are missing or cutoff violated.
    """
    df = _read_table(Path(path))
    required = [f"f{i}" for i in range(12)] + ["treatment", "conversion"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Invalid Criteo schema; missing columns: {missing}")
    if event_time_cutoff is not None and event_time_col in df.columns:
        enforce_event_time_cutoff(df, event_time_cutoff, event_time_col=event_time_col)

    rename = {f"f{i}": f"x{i}" for i in range(12)}
    out = df.rename(columns=rename).copy()
    out["outcome"] = out["conversion"].astype(int)
    out["treatment"] = out["treatment"].astype(int)
    if "customer_id" not in out.columns:
        out["customer_id"] = [f"criteo_{i:07d}" for i in range(len(out))]
    feature_cols = [f"x{i}" for i in range(12)]
    keep = ["customer_id", *feature_cols, "treatment", "outcome"]
    if event_time_col in out.columns:
        keep.append(event_time_col)
    return out[keep]


def load_hillstrom(
    path: Path | str,
    event_time_cutoff: str | pd.Timestamp | None = None,
    event_time_col: str = "event_time",
) -> pd.DataFrame:
    """Load Hillstrom email marketing data and adapt it to the canonical schema.

    Args:
        path: Path to Hillstrom CSV or Parquet file.
        event_time_cutoff: Optional exclusive event-time cutoff.
        event_time_col: Name of timestamp column if present.

    Returns:
        DataFrame with canonical id, numeric covariates, binary treatment, and outcome.

    Raises:
        ValueError: If required columns are missing or cutoff violated.
    """
    df = _read_table(Path(path))
    required = ["segment", "visit", "conversion"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Invalid Hillstrom schema; missing columns: {missing}")
    if event_time_cutoff is not None and event_time_col in df.columns:
        enforce_event_time_cutoff(df, event_time_cutoff, event_time_col=event_time_col)

    out = df.copy()
    segment_map = {"No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 1}
    out["treatment"] = out["segment"].map(segment_map)
    if out["treatment"].isna().any():
        out["treatment"] = out["segment"].astype(str).str.contains("E-Mail").astype(int)
    out["outcome"] = out["conversion"].astype(int)
    if "customer_id" not in out.columns:
        out["customer_id"] = [f"hillstrom_{i:07d}" for i in range(len(out))]

    excluded = {"segment", "visit", "conversion", "spend", "customer_id", event_time_col}
    numeric_cols = [
        c
        for c in out.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(out[c])
    ]
    validate_no_post_treatment_features(numeric_cols)
    out = out.rename(columns={c: f"x{i}" for i, c in enumerate(numeric_cols)})
    feature_cols = [f"x{i}" for i in range(len(numeric_cols))]
    keep = ["customer_id", *feature_cols, "treatment", "outcome"]
    if event_time_col in out.columns:
        keep.append(event_time_col)
    return out[keep]
