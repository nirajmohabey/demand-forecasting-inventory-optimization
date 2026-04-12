"""
Generate synthetic weekly STORE_SKU demand for offline demos when no CSV is present.
Run from project root: python experiments/generate_demo_data.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def write_demo_demand_csv(
    out: Path,
    n_series: int = 12,
    n_weeks: int = 120,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2019-05-06")
    dates = pd.date_range(start, periods=n_weeks, freq="W-MON")

    rows = []
    for i in range(n_series):
        store = 100 + (i % 4)
        sku = 120_000_000 + i * 10_000
        uid = f"store_{store}_SKU_{sku}"
        level = 30 + i * 5
        t = np.arange(n_weeks)
        seasonal = 8 * np.sin(2 * np.pi * t / 13)
        noise = rng.normal(0, 6, n_weeks)
        drift = 0.02 * t
        y = np.maximum(0, level + seasonal + noise + drift)
        for d, v in zip(dates, y):
            rows.append(
                {
                    "STORE_SKU": uid,
                    "DATE": d.strftime("%Y-%m-%d"),
                    "UNITS": round(float(v), 2),
                }
            )

    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "raw" / "demand_weekly.csv",
        help="Output CSV path",
    )
    parser.add_argument("--n-series", type=int, default=12)
    parser.add_argument("--n-weeks", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    write_demo_demand_csv(args.out, args.n_series, args.n_weeks, args.seed)
    print(f"Wrote demo demand to {args.out}")


if __name__ == "__main__":
    main()
