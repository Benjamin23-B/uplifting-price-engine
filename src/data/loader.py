"""Dataset loaders with strict event-time cutoff enforcement."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_criteo(path: Path, event_time_cutoff: str) -> pd.DataFrame:
    """Load Criteo uplift data and drop all rows/events at or after the cutoff."""
    raise NotImplementedError("Implement Criteo loader with event-time cutoff.")


def load_hillstrom(path: Path, event_time_cutoff: str) -> pd.DataFrame:
    """Load Hillstrom data and enforce the event-time cutoff when timestamps exist."""
    raise NotImplementedError("Implement Hillstrom loader with event-time cutoff.")


def build_point_in_time_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Construct point-in-time features without using post-treatment information."""
    raise NotImplementedError("Implement point-in-time feature construction.")
