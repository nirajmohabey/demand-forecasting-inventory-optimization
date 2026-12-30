"""End-to-end: load → forecast CV → inventory simulation → business impact."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from decision.impact import summarize_impact, write_json
from decision.policy import forecast_error_spread, reorder_point
from decision.simulation import (
    fixed_lot,
    simulation_costs,
    simulate_inventory,
)
from evaluation.metrics import compare_models
from forecasting.runner import (
    fit_forecast_mstl_only,
    model_names,
    run_cross_validation,
)
from src.config import load_config
from src.csv_export import write_report
from src.loader import load_demand_csv, temporal_split, train_validation_frame


def _ensure_demo_data(csv_path: Path) -> None:
    if csv_path.exists():
        return
    from experiments.generate_demo_data import write_demo_demand_csv

    write_demo_demand_csv(csv_path)


BASELINE, MSTL = "HistoricAverage", "MSTL"


def _forecast_mstl(history: pd.DataFrame, **settings: Any) -> dict[str, np.ndarray]:
    """Return each series' MSTL forecast in date order, or raise when one is missing or invalid."""
    rows = fit_forecast_mstl_only(history, **settings)
    if rows.index.name == "unique_id" and "unique_id" not in rows:
        rows = rows.reset_index()
    rows = rows.sort_values(["unique_id", "ds"])
    if rows.duplicated(["unique_id", "ds"]).any():
        raise ValueError("Duplicate forecast dates")
    forecasts = {uid: part["MSTL"].to_numpy(dtype=float) for uid, part in rows.groupby("unique_id")}
    for uid in history["unique_id"].unique():
        values = forecasts.get(uid, np.array([]))
        if len(values) != settings["horizon"] or not np.isfinite(values).all():
            raise ValueError(f"Missing or invalid MSTL forecast for {uid}")
    return forecasts


def _weekly_means(
    trainval: pd.DataFrame, test: pd.DataFrame, lead_times: list[int], **settings: Any
) -> dict[tuple[str, int, str], np.ndarray]:
    """
    Expected weekly demand over the lead time, refreshed at the end of every test week.

    Week t's value uses the demand of week t and before. Both policies get the same data.
    The key is (policy, lead time, series), and the value has one entry per test week.
    """
    rows = pd.concat([trainval, test], ignore_index=True).sort_values(["unique_id", "ds"])
    means: dict[tuple[str, int, str], list[float]] = {}
    for week in sorted(test["ds"].unique()):
        known = rows[rows["ds"] <= week]
        forecasts = _forecast_mstl(known, horizon=max(lead_times), **settings)
        average = known.groupby("unique_id")["y"].mean()
        for uid in test.loc[test["ds"] == week, "unique_id"]:
            for lead in lead_times:
                means.setdefault((BASELINE, lead, uid), []).append(float(average[uid]))
                means.setdefault((MSTL, lead, uid), []).append(max(0.0, float(forecasts[uid][:lead].mean())))
    return {key: np.array(values) for key, values in means.items()}


def _simulate_policy(
    policy: str,
    lead: int,
    demand: dict[str, np.ndarray],
    means: dict[tuple[str, int, str], np.ndarray],
    spread: dict[tuple[str, str], float],
    lots: dict[str, float],
    *,
    z: float,
    start_inv: float,
    h_cost: float,
    s_cost: float,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Run one policy over every series. Return its totals and its weekly reorder points."""
    totals = {"total_holding_cost": 0.0, "total_stockout_cost": 0.0, "total_inventory_cost": 0.0, "total_stockout_units": 0.0}
    service, levels = [], {}
    for uid, y_test in demand.items():
        levels[uid] = np.array([reorder_point(mu, lead, spread[policy, uid], z) for mu in means[policy, lead, uid]])
        result = simulate_inventory(y_test, levels[uid], start_inv, lead, h_cost, s_cost, lots[uid])
        costs = simulation_costs(result, h_cost, s_cost)
        totals["total_holding_cost"] += costs["holding_cost"]
        totals["total_stockout_cost"] += costs["stockout_cost"]
        totals["total_inventory_cost"] += costs["total_cost"]
        totals["total_stockout_units"] += result.total_stockout_units
        service.append(result.service_level)
    totals["mean_service_level"] = float(np.mean(service))
    return totals, levels


def run_pipeline(config_path: str | Path | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    np.random.seed(int(cfg["project"]["random_seed"]))

    raw = Path(cfg["data"]["raw_csv"])
    if not raw.exists() and raw != cfg["_project_root"] / "data/raw/demand_weekly.csv":
        raise FileNotFoundError(raw)
    _ensure_demo_data(raw)

    df = load_demand_csv(
        str(raw),
        series_id_col=cfg["data"]["series_id_col"],
        date_col=cfg["data"]["date_col"],
        target_col=cfg["data"]["target_col"],
        encoding=cfg["data"].get("encoding", "utf-8"),
        min_obs_per_series=int(cfg["data"]["min_obs_per_series"]),
    )

    sp = cfg["splits"]
    train, val, test, t1, t2 = temporal_split(
        df,
        train_frac=float(sp["train_frac"]),
        val_frac=float(sp["val_frac"]),
        train_end_date=sp.get("train_end_date"),
        val_end_date=sp.get("val_end_date"),
    )
    trainval = train_validation_frame(train, val)

    if len(test) == 0:
        raise ValueError("Test split is empty; relax split fractions or add data.")

    fc_cfg = cfg["forecasting"]
    freq = str(cfg["data"]["freq"])
    horizon = int(fc_cfg["horizon"])
    n_win = int(fc_cfg["cv_n_windows"])
    step = int(fc_cfg["cv_step_size"])
    season = int(fc_cfg["season_length"])

    dec = cfg["decision"]
    z = float(dec["service_level_z"])
    h_cost = float(dec["unit_holding_cost_per_week"])
    s_cost = float(dec["unit_stockout_cost"])
    start_inv = float(dec["starting_inventory_units"])
    default_oq = dec.get("default_order_quantity")
    order_qty = float(default_oq) if default_oq is not None else None

    lt_nom = int(cfg["lead_time"]["weeks_nominal"])
    scenarios = cfg["lead_time"]["scenarios"]
    max_tw = cfg["simulation"].get("max_test_weeks")
    max_tw = int(max_tw) if max_tw is not None else None

    lead_times = sorted({lt_nom, *(int(weeks) for weeks in scenarios.values())})
    test = test.sort_values(["unique_id", "ds"])
    if max_tw is not None:
        test_used = test.groupby("unique_id", sort=False).head(max_tw)
    else:
        test_used = test
    demand = {uid: part["y"].to_numpy(dtype=float) for uid, part in test_used.groupby("unique_id", sort=False)}
    stage = "cross_validation"
    try:
        cv_df = run_cross_validation(
            trainval, freq=freq, horizon=horizon, n_windows=n_win,
            step_size=step, season_length=season, n_jobs=1,
        )
        if cv_df.empty or not np.isfinite(cv_df[model_names()].to_numpy()).all():
            raise ValueError("Incomplete cross-validation predictions")
        if cv_df.index.name == "unique_id" and "unique_id" not in cv_df:
            cv_df = cv_df.reset_index()
        metrics = compare_models(cv_df, "y", model_names())
        stage = "mstl_forecast"
        means = _weekly_means(trainval, test_used, lead_times, freq=freq, season_length=season)
        lots, spread = {}, {}
        for uid in demand:
            history = trainval.loc[trainval["unique_id"] == uid, "y"]
            if len(history) < 2:
                raise ValueError(f"Insufficient history for {uid}")
            lots[uid] = fixed_lot(history, lt_nom, order_qty)
            errors = cv_df[cv_df["unique_id"] == uid]
            for policy in (BASELINE, MSTL):
                spread[policy, uid] = forecast_error_spread(errors["y"], errors[policy])
    except Exception as exc:
        failure = {"status": "failed", "stage": stage, "error": str(exc)}
        for key in ("impact_path", "simulation_path"):
            write_json(Path(cfg["output"][key]), failure)
        raise RuntimeError(f"{stage} failed: {exc}") from exc

    metrics_path = Path(cfg["output"]["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(metrics, metrics_path)
    costs = {"z": z, "start_inv": start_inv, "h_cost": h_cost, "s_cost": s_cost}
    simulated = {
        (policy, lead): _simulate_policy(policy, lead, demand, means, spread, lots, **costs)
        for policy in (BASELINE, MSTL)
        for lead in lead_times
    }
    baseline, baseline_rop = simulated[BASELINE, lt_nom]
    treatment, treatment_rop = simulated[MSTL, lt_nom]

    decision_rows = [
        {
            "unique_id": uid,
            # The first decision, at the end of the first test week. Later weeks refresh it.
            "mu_historic_avg": means[BASELINE, lt_nom, uid][0],
            "mu_mstl": means[MSTL, lt_nom, uid][0],
            "forecast_error_historic_avg": spread[BASELINE, uid],
            "forecast_error_mstl": spread[MSTL, uid],
            "rop_historic_avg": baseline_rop[uid][0],
            "rop_mstl": treatment_rop[uid][0],
            "mean_rop_historic_avg": float(baseline_rop[uid].mean()),
            "mean_rop_mstl": float(treatment_rop[uid].mean()),
            "lead_time_weeks_nominal": lt_nom,
            "order_quantity": lots[uid],
        }
        for uid in demand
    ]

    reported = ("total_holding_cost", "total_stockout_cost", "mean_service_level")
    sim_summary: dict[str, Any] = {
        "status": "complete",
        "scenarios": {
            name: {
                "lead_time_weeks": int(weeks),
                "baseline": {key: simulated[BASELINE, int(weeks)][0][key] for key in reported},
                "mstl_policy": {key: simulated[MSTL, int(weeks)][0][key] for key in reported},
            }
            for name, weeks in scenarios.items()
        },
        "split": {"train_end": str(t1), "val_end": str(t2)},
    }

    decisions_path = Path(cfg["output"]["decisions_path"])
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(pd.DataFrame(decision_rows), decisions_path)

    impact = summarize_impact(baseline, treatment)
    write_json(Path(cfg["output"]["impact_path"]), impact)
    write_json(Path(cfg["output"]["simulation_path"]), sim_summary)

    return {
        "metrics": metrics,
        "impact": impact,
        "n_series_trainval": trainval["unique_id"].nunique(),
        "n_series_test": test["unique_id"].nunique(),
        "rows_train": len(train),
        "rows_val": len(val),
        "rows_test": len(test),
    }


def print_summary(result: dict[str, Any]) -> None:
    print("\n=== Simulated business impact (test window; see configs for cost params) ===")
    print(json.dumps(result["impact"], indent=2))
    print("\n=== Forecast accuracy (rolling cross-validation, train+val) ===")
    print(result["metrics"].to_string(index=False))
