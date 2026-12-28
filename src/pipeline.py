"""End-to-end: load → forecast CV → inventory simulation → business impact."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from decision.impact import summarize_impact, write_json
from decision.policy import reorder_point
from decision.simulation import (
    fixed_lot,
    iter_test_weekly_actuals,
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

    forecast_weeks = max(horizon, lt_nom, *(int(x) for x in scenarios.values()))
    stage = "cross_validation"
    try:
        cv_df = run_cross_validation(
            trainval, freq=freq, horizon=horizon, n_windows=n_win,
            step_size=step, season_length=season, n_jobs=1,
        )
        if cv_df.empty or not np.isfinite(cv_df[model_names()].to_numpy()).all():
            raise ValueError("Incomplete cross-validation predictions")
        metrics = compare_models(cv_df, "y", model_names())
        stage = "mstl_forecast"
        fc_mstl = fit_forecast_mstl_only(
            trainval, freq=freq, horizon=forecast_weeks, season_length=season
        )
        if fc_mstl.index.name == "unique_id" and "unique_id" not in fc_mstl:
            fc_mstl = fc_mstl.reset_index()
        fc_mstl = fc_mstl.sort_values(["unique_id", "ds"])
        if fc_mstl.duplicated(["unique_id", "ds"]).any():
            raise ValueError("Duplicate forecast dates")
        lots = {}
        for uid in test["unique_id"].unique():
            history = trainval.loc[trainval["unique_id"] == uid, "y"]
            if len(history) < 2:
                raise ValueError(f"Insufficient history for {uid}")
            predicted = fc_mstl.loc[fc_mstl["unique_id"] == uid, "MSTL"]
            if len(predicted) != forecast_weeks or not np.isfinite(predicted).all():
                raise ValueError(f"Missing or invalid MSTL forecast for {uid}")
            lots[uid] = fixed_lot(history, lt_nom, order_qty)
    except Exception as exc:
        failure = {"status": "failed", "stage": stage, "error": str(exc)}
        for key in ("impact_path", "simulation_path"):
            write_json(Path(cfg["output"][key]), failure)
        raise RuntimeError(f"{stage} failed: {exc}") from exc

    metrics_path = Path(cfg["output"]["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(metrics, metrics_path)
    decision_rows = []
    sim_summary: dict[str, Any] = {"status": "complete", "scenarios": {}, "split": {"train_end": str(t1), "val_end": str(t2)}}

    baseline_agg = {
        "total_holding_cost": 0.0,
        "total_stockout_cost": 0.0,
        "total_inventory_cost": 0.0,
        "total_stockout_units": 0.0,
        "mean_service_level": [],
    }
    treat_agg = {
        "total_holding_cost": 0.0,
        "total_stockout_cost": 0.0,
        "total_inventory_cost": 0.0,
        "total_stockout_units": 0.0,
        "mean_service_level": [],
    }

    for uid, y_test in iter_test_weekly_actuals(test, max_tw):
        hist = trainval[trainval["unique_id"] == uid]
        if len(hist) < 2:
            continue
        y_hist = hist["y"].astype(float)
        mu_ha = float(y_hist.mean())
        sig = float(y_hist.std(ddof=1)) if len(y_hist) > 1 else 0.0

        mrow = fc_mstl[fc_mstl["unique_id"] == uid].head(max(horizon, lt_nom))
        mu_mstl = float(mrow["MSTL"].mean())

        rop_ha = reorder_point(mu_ha, lt_nom, sig, z)
        rop_mstl = reorder_point(mu_mstl, lt_nom, sig, z)
        decision_rows.append(
            {
                "unique_id": uid,
                "mu_historic_avg": mu_ha,
                "mu_mstl": mu_mstl,
                "sigma_weekly_hist": sig,
                "rop_historic_avg": rop_ha,
                "rop_mstl": rop_mstl,
                "lead_time_weeks_nominal": lt_nom,
                "order_quantity": lots[uid],
            }
        )

        res_b = simulate_inventory(
            y_test,
            rop_ha,
            start_inv,
            lt_nom,
            h_cost,
            s_cost,
            lots[uid],
        )
        res_t = simulate_inventory(
            y_test,
            rop_mstl,
            start_inv,
            lt_nom,
            h_cost,
            s_cost,
            lots[uid],
        )
        cb = simulation_costs(res_b, h_cost, s_cost)
        ct = simulation_costs(res_t, h_cost, s_cost)
        baseline_agg["total_holding_cost"] += cb["holding_cost"]
        baseline_agg["total_stockout_cost"] += cb["stockout_cost"]
        baseline_agg["total_inventory_cost"] += cb["total_cost"]
        baseline_agg["total_stockout_units"] += res_b.total_stockout_units
        baseline_agg["mean_service_level"].append(res_b.service_level)
        treat_agg["total_holding_cost"] += ct["holding_cost"]
        treat_agg["total_stockout_cost"] += ct["stockout_cost"]
        treat_agg["total_inventory_cost"] += ct["total_cost"]
        treat_agg["total_stockout_units"] += res_t.total_stockout_units
        treat_agg["mean_service_level"].append(res_t.service_level)

    for name, L in scenarios.items():
        L = int(L)
        sc_b = {"holding": 0.0, "stockout": 0.0, "service": []}
        sc_t = {"holding": 0.0, "stockout": 0.0, "service": []}
        for uid, y_test in iter_test_weekly_actuals(test, max_tw):
            hist = trainval[trainval["unique_id"] == uid]
            if len(hist) < 2:
                continue
            y_hist = hist["y"].astype(float)
            mu_ha = float(y_hist.mean())
            sig = float(y_hist.std(ddof=1)) if len(y_hist) > 1 else 0.0
            mrow = fc_mstl[fc_mstl["unique_id"] == uid].head(max(horizon, L))
            mu_mstl = float(mrow["MSTL"].mean())
            rb = reorder_point(mu_ha, L, sig, z)
            rt = reorder_point(mu_mstl, L, sig, z)
            sb = simulate_inventory(y_test, rb, start_inv, L, h_cost, s_cost, lots[uid])
            st = simulate_inventory(y_test, rt, start_inv, L, h_cost, s_cost, lots[uid])
            xb = simulation_costs(sb, h_cost, s_cost)
            xt = simulation_costs(st, h_cost, s_cost)
            sc_b["holding"] += xb["holding_cost"]
            sc_b["stockout"] += xb["stockout_cost"]
            sc_b["service"].append(sb.service_level)
            sc_t["holding"] += xt["holding_cost"]
            sc_t["stockout"] += xt["stockout_cost"]
            sc_t["service"].append(st.service_level)
        sim_summary["scenarios"][name] = {
            "lead_time_weeks": L,
            "baseline": {
                "total_holding_cost": sc_b["holding"],
                "total_stockout_cost": sc_b["stockout"],
                "mean_service_level": float(np.mean(sc_b["service"])) if sc_b["service"] else 0.0,
            },
            "mstl_policy": {
                "total_holding_cost": sc_t["holding"],
                "total_stockout_cost": sc_t["stockout"],
                "mean_service_level": float(np.mean(sc_t["service"])) if sc_t["service"] else 0.0,
            },
        }

    baseline_agg["mean_service_level"] = float(np.mean(baseline_agg["mean_service_level"] or [0]))
    treat_agg["mean_service_level"] = float(np.mean(treat_agg["mean_service_level"] or [0]))

    decisions_path = Path(cfg["output"]["decisions_path"])
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(pd.DataFrame(decision_rows), decisions_path)

    impact = summarize_impact(
        {
            "total_holding_cost": baseline_agg["total_holding_cost"],
            "total_stockout_cost": baseline_agg["total_stockout_cost"],
            "total_inventory_cost": baseline_agg["total_inventory_cost"],
            "total_stockout_units": baseline_agg["total_stockout_units"],
            "mean_service_level": baseline_agg["mean_service_level"],
        },
        {
            "total_holding_cost": treat_agg["total_holding_cost"],
            "total_stockout_cost": treat_agg["total_stockout_cost"],
            "total_inventory_cost": treat_agg["total_inventory_cost"],
            "total_stockout_units": treat_agg["total_stockout_units"],
            "mean_service_level": treat_agg["mean_service_level"],
        },
    )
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
