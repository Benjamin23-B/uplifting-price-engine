"""Phase 1 gate: scaffold, config, and dependency import checks."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_required_project_files_exist() -> None:
    """Verify the scaffold contains all required project files."""
    required = [
        ROOT / "AGENTS.md",
        ROOT / "SKILLS.md",
        ROOT / "IMPLEMENTATION_PLAN.md",
        ROOT / "requirements.txt",
        ROOT / "configs" / "config.yaml",
        ROOT / "run_pipeline.py",
        ROOT / "src" / "data" / "synthetic_scm.py",
        ROOT / "src" / "data" / "loader.py",
        ROOT / "src" / "data" / "diagnostics.py",
        ROOT / "src" / "models" / "base.py",
        ROOT / "src" / "models" / "meta_learners.py",
        ROOT / "src" / "models" / "dml_forest.py",
        ROOT / "src" / "models" / "calibration.py",
        ROOT / "src" / "eval" / "metrics.py",
        ROOT / "src" / "eval" / "sensitivity.py",
        ROOT / "src" / "policy" / "optimizer.py",
        ROOT / "src" / "policy" / "guardrails.py",
        ROOT / "src" / "api" / "schemas.py",
        ROOT / "src" / "api" / "main.py",
    ]
    missing = [str(p) for p in required if not p.exists()]
    assert not missing, f"Missing project files: {missing}"


def test_dependencies_import() -> None:
    """Gate 1: required causal/ML/serving dependencies import successfully."""
    import econml  # noqa: F401
    import fastapi  # noqa: F401
    import lightgbm  # noqa: F401
    import pydantic  # noqa: F401
    import scipy  # noqa: F401


def test_config_has_causal_guardrails() -> None:
    """Config must define seeds, clipping, treatment arms, and policy limits."""
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    assert cfg["project"]["seed"] == 42
    assert cfg["propensity"]["clip_min"] == 0.05
    assert cfg["propensity"]["clip_max"] == 0.95
    assert cfg["propensity"]["n_folds"] >= 5
    assert len(cfg["treatments"]["arms"]) == 3
    assert cfg["treatments"]["global_holdout_fraction"] == 0.10
    assert cfg["policy"]["budget"] > 0
    assert cfg["model"]["random_state"] == 42
