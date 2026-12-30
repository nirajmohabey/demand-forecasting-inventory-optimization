import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from decision.impact import summarize_impact
from src import pipeline
from src.loader import temporal_split


@pytest.fixture
def config(tmp_path, monkeypatch):
    frame = pd.DataFrame({"STORE_SKU": "A", "DATE": pd.date_range("2023-01-02", periods=80, freq="W-MON"), "UNITS": 100})
    path = tmp_path / "sales.csv"
    frame.to_csv(path, index=False)
    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/default.yaml").read_text(encoding="utf8"))
    for k, v in cfg["output"].items():
        cfg["output"][k] = str(tmp_path / Path(v).name)
    cfg["data"]["raw_csv"] = str(path)
    monkeypatch.setattr(pipeline, "load_config", lambda _: cfg)
    monkeypatch.setattr(pipeline, "run_cross_validation", lambda *a, **kw: pd.DataFrame({
        "unique_id": ["A"], **{col: [100.0] for col in ("y", *pipeline.model_names())}
    }))
    return frame, path, cfg


def forecast(rows, **kw):
    n = kw["horizon"]
    return pd.DataFrame({"ds": pd.date_range(rows.ds.max(), periods=n+1, freq="W-MON")[1:],
                         "unique_id": "A", "MSTL": np.repeat(90.0, n)})


def test_simulated_orders_use_only_pretest_rows(config, monkeypatch):
    frame, path, cfg = config
    monkeypatch.setattr(pipeline, "fit_forecast_mstl_only", forecast)
    calls = []
    original = pipeline.simulate_inventory

    def record(*args):
        result = original(*args)
        calls.append((args[-1], result.orders[:-1]))
        return result

    monkeypatch.setattr(pipeline, "simulate_inventory", record)
    result = pipeline.run_pipeline()
    assert (result["rows_train"], result["rows_val"], result["rows_test"]) == (56, 12, 12)
    assert len(calls) == 6 and all(q == 400 for q, _ in calls)
    frame.loc[79, "UNITS"] = 9999
    frame.to_csv(path, index=False)
    pipeline.run_pipeline()
    assert calls[:6] == calls[6:]
    cfg["decision"]["default_order_quantity"] = 75
    pipeline.run_pipeline()
    assert all(q == 75 for q, _ in calls[-6:])


@pytest.mark.parametrize("problem", ["exception", "missing", "invalid", "duplicate", "cv"])
def test_bad_forecast_is_never_scored_as_baseline(config, monkeypatch, problem):
    _, _, cfg = config

    def broken(*args, **kw):
        if problem in ("exception", "cv"):
            raise ArithmeticError("forecast error")
        rows = forecast(*args, **kw)
        if problem == "missing":
            return rows.iloc[:0]
        if problem == "duplicate":
            return pd.concat([rows, rows])
        return rows.assign(MSTL=np.nan)

    monkeypatch.setattr(pipeline, "run_cross_validation" if problem == "cv" else "fit_forecast_mstl_only", broken)
    with pytest.raises(RuntimeError, match="failed"):
        pipeline.run_pipeline()
    for key in ("impact_path", "simulation_path"):
        status = json.loads(Path(cfg["output"][key]).read_text())
        assert status["status"] == "failed" and "treatment" not in status


def test_no_percentage_from_zero():
    delta = summarize_impact({}, {"total_inventory_cost": 3, "total_stockout_units": 10})["delta"]
    assert delta["total_inventory_cost_pct_vs_baseline"] is None
    assert delta["stockout_units_reduction_pct"] is None
    json.dumps(delta, allow_nan=False)


def test_custom_cutoffs_are_inclusive():
    df = pd.DataFrame({"ds": pd.date_range("2021-01-01", periods=10)})
    a,b,c,_,_ = temporal_split(df, .5, .3, "2021-01-04", "2021-01-08")
    assert (len(a), len(b), len(c)) == (4,4,2)
    with pytest.raises(ValueError):
        temporal_split(df, .5, .3, "2021-01-08", "2021-01-03")


def test_forecast_is_refreshed_weekly_and_never_sees_the_future(config, monkeypatch):
    frame, _, cfg = config
    cutoffs = []

    def record(rows, **kw):
        cutoffs.append(rows.ds.max())
        return forecast(rows, **kw)

    monkeypatch.setattr(pipeline, "fit_forecast_mstl_only", record)
    pipeline.run_pipeline()
    assert cutoffs == list(pd.to_datetime(frame.DATE.iloc[-12:]))


def test_safety_stock_follows_each_policys_own_error(config, monkeypatch):
    _, _, cfg = config
    monkeypatch.setattr(pipeline, "fit_forecast_mstl_only", forecast)
    monkeypatch.setattr(pipeline, "run_cross_validation", lambda *a, **kw: pd.DataFrame({
        "unique_id": ["A", "A"], "y": [100.0, 100.0], "SeasonalNaive": [100.0, 100.0],
        "HistoricAverage": [100.0, 100.0], "MSTL": [90.0, 110.0],
    }))
    pipeline.run_pipeline()
    row = pd.read_csv(cfg["output"]["decisions_path"]).iloc[0]
    assert row.forecast_error_historic_avg == 0 and row.rop_historic_avg == 200
    assert row.forecast_error_mstl == 10
    assert row.rop_mstl == pytest.approx(90 * 2 + 1.65 * 10 * 2**0.5)


def test_weekly_reorder_points():
    demand = np.array([10.0, 10.0, 10.0])
    result = pipeline.simulate_inventory(demand, np.array([0.0, 100.0, 0.0]), 50, 1, 1, 1, 5)
    assert result.orders == (0, 5, 0)
    for bad in (np.array([1.0]), np.array([1.0, -1.0, 1.0]), np.nan, -1.0):
        with pytest.raises(ValueError):
            pipeline.simulate_inventory(demand, bad, 50, 1, 1, 1, 5)
