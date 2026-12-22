"""End-to-end CLI entrypoint for the uplift pricing engine.

Usage:
    python run_pipeline.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the uplift pricing pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "data", "train", "evaluate", "optimize"],
        default="all",
        help="Pipeline stage to execute.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    raise NotImplementedError(
        f"Pipeline stages are not implemented yet (requested config={args.config}, stage={args.stage})."
    )


if __name__ == "__main__":
    raise SystemExit(main())
