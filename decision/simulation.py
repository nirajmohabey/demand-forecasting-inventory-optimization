"""
Discrete-week inventory simulation: orders at ROP with lead-time delay.
Uses lost sales; reorder uses inventory position = on-hand + on-order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SimResult:
    weeks: int
    total_stockout_units: float
    total_holding_units_weeks: float
    n_stockout_weeks: int
    service_level: float


def simulate_inventory(
    demand_series: np.ndarray,
    rop: float,
    starting_inventory: float,
    lead_time_weeks: int,
    unit_holding_cost: float,
    unit_stockout_cost: float,
    order_qty: float | None = None,
) -> SimResult:
    """
    Week-by-week state: receive pipeline arrivals, fulfill demand (lost sales),
    then if inventory position is below ROP, place a fixed lot arriving after L weeks.

    unit_*_cost are only used upstream in simulation_costs(); kept here for a
    stable signature and future extensions.
    """
    d = np.asarray(demand_series, dtype=float)
    n = len(d)
    if n == 0:
        return SimResult(0, 0.0, 0.0, 0, 1.0)

    mu = float(np.nanmean(d))
    if not np.isfinite(mu):
        mu = 0.0
    lt = int(max(lead_time_weeks, 1))
    if order_qty is None:
        lot = max(mu * lt * 2.0, max(rop * 0.5, 1.0))
    else:
        lot = float(order_qty)

    on_hand = float(starting_inventory)
    pipeline: dict[int, float] = {}
    stockout_units = 0.0
    holding_units_weeks = 0.0
    stockout_weeks = 0
    fulfilled_total = 0.0
    demand_total = float(np.nansum(d))

    for t in range(n):
        on_hand += pipeline.pop(t, 0.0)
        dem = float(d[t]) if np.isfinite(d[t]) else 0.0
        inv_pos_pre = max(on_hand, 0.0)
        ship = min(inv_pos_pre, dem)
        fulfilled_total += ship
        if dem > ship:
            stockout_units += dem - ship
            stockout_weeks += 1
        on_hand = inv_pos_pre - ship

        ip = on_hand + sum(pipeline.values())
        if ip < rop:
            arr = t + lt
            pipeline[arr] = pipeline.get(arr, 0.0) + lot

        holding_units_weeks += max(on_hand, 0.0)

    sl = fulfilled_total / demand_total if demand_total > 0 else 1.0
    return SimResult(
        weeks=n,
        total_stockout_units=stockout_units,
        total_holding_units_weeks=holding_units_weeks,
        n_stockout_weeks=stockout_weeks,
        service_level=float(sl),
    )


def simulation_costs(
    res: SimResult,
    unit_holding_cost: float,
    unit_stockout_cost: float,
) -> dict[str, float]:
    hold_cost = res.total_holding_units_weeks * unit_holding_cost
    so_cost = res.total_stockout_units * unit_stockout_cost
    return {
        "holding_cost": hold_cost,
        "stockout_cost": so_cost,
        "total_cost": hold_cost + so_cost,
    }


def iter_test_weekly_actuals(
    test_df: pd.DataFrame,
    max_weeks: int | None = None,
):
    g = test_df.sort_values(["unique_id", "ds"]).groupby("unique_id", sort=False)
    for uid, part in g:
        y = part["y"].values.astype(float)
        if max_weeks is not None:
            y = y[: int(max_weeks)]
        yield uid, y
