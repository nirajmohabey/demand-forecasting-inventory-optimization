"""CLI entry for the demand forecasting and inventory optimization pipeline."""
from __future__ import annotations

import argparse

from src.pipeline import print_summary, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demand Forecasting and Inventory Optimization System",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config (default: configs/default.yaml)",
    )
    args = parser.parse_args()
    result = run_pipeline(args.config)
    print_summary(result)


if __name__ == "__main__":
    main()
