"""End-to-end smoke test with temporary config paths."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml

from experiments.generate_demo_data import write_demo_demand_csv
from src.pipeline import run_pipeline


def test_pipeline_runs(tmp_path: Path) -> None:
    csv = tmp_path / "demand.csv"
    write_demo_demand_csv(csv, n_series=6, n_weeks=80, seed=1)
    csv.write_text(csv.read_text(encoding="utf-8").replace("store_100_", "-store_100_"), encoding="utf-8")

    cfg_in = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg = yaml.safe_load(cfg_in.read_text(encoding="utf-8"))
    cfg["data"]["raw_csv"] = str(csv)
    cfg["data"]["min_obs_per_series"] = 24
    cfg["forecasting"]["cv_n_windows"] = 2
    cfg["forecasting"]["cv_step_size"] = 2
    cfg["output"]["metrics_path"] = str(tmp_path / "metrics.csv")
    cfg["output"]["decisions_path"] = str(tmp_path / "decisions.csv")
    cfg["output"]["impact_path"] = str(tmp_path / "impact.json")
    cfg["output"]["simulation_path"] = str(tmp_path / "sim.json")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.dump(cfg), encoding="utf-8")

    out = run_pipeline(cfg_path)
    assert "metrics" in out
    assert len(out["metrics"]) >= 3
    assert (tmp_path / "metrics.csv").exists()
    assert "'-store_100_" in (tmp_path / "decisions.csv").read_text(encoding="utf-8")
    assert "'-store_100_" not in csv.read_text(encoding="utf-8")
