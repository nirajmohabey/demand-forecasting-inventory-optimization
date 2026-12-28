"""Aggregate business metrics from simulation outputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def summarize_impact(
    baseline: dict[str, Any],
    treatment: dict[str, Any],
) -> dict[str, Any]:
    """
    Compare baseline vs treatment policies on simulated costs and service.
    Returns structured deltas for reporting.
    """
    out: dict[str, Any] = {
        "baseline": baseline,
        "treatment": treatment,
        "delta": {},
    }
    for k in ["total_holding_cost", "total_stockout_cost", "total_inventory_cost"]:
        b = float(baseline.get(k, 0))
        tr = float(treatment.get(k, 0))
        out["delta"][k] = tr - b
        out["delta"][f"{k}_pct_vs_baseline"] = (
            (tr - b) / b * 100.0 if b != 0 else (0.0 if tr == 0 else None)
        )
    bs = float(baseline.get("mean_service_level", 0))
    ts = float(treatment.get("mean_service_level", 0))
    out["delta"]["mean_service_level_pp"] = (ts - bs) * 100.0
    units = float(baseline.get("total_stockout_units", 0))
    other = float(treatment.get("total_stockout_units", 0))
    out["delta"]["stockout_units_reduction_pct"] = (
        (units - other) / units * 100 if units else (0.0 if other == 0 else None)
    )
    return out


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
