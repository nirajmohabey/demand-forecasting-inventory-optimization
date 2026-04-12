#!/usr/bin/env python3
"""Run full pipeline (same as python -m src.cli)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import print_summary, run_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    result = run_pipeline(args.config)
    print_summary(result)


if __name__ == "__main__":
    main()
