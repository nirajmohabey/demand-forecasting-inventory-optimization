"""
Discrete-week inventory simulation: orders at ROP with lead-time delay.
Uses lost sales; reorder uses inventory position = on-hand + on-order.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd


@dataclass
class SimResult:
    weeks: int
    total_stockout_units: float
    total_holding_units_weeks: float
    n_stockout_weeks: int
    service_level: float
    orders: tuple[float, ...] = ()  # Units ordered at the end of each week.


def _demand(values: np.ndarray) -> np.ndarray:
    d = np.asarray(values, dtype=float)
    if d.ndim != 1 or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Demand must be a one-dimensional series of finite nonnegative values")
    return d


def _lead_time(weeks: int) -> int:
    if isinstance(weeks, bool) or not isinstance(weeks, Integral) or weeks < 1:
        raise ValueError("lead_time_weeks must be a positive integer")
    return int(weeks)


def _validate_nonnegative(**values: float) -> None:
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")


def _lot(quantity: float | None) -> float:
    if quantity is None or quantity == 0:
        raise ValueError("Provide a positive order_qty determined before simulation")
    _validate_nonnegative(order_qty=quantity)
    return float(quantity)


def fixed_lot(
    history: np.ndarray, lead_time_weeks: int, order_qty: float | None = None
) -> float:
    """Size one lot from pre-simulation observations or a configured quantity."""
    weeks = _lead_time(lead_time_weeks)
    observed = _demand(history)
    if order_qty is not None:
        return _lot(order_qty)
    if not observed.size:
        raise ValueError("Provide demand history or an explicit order_qty")
    return _lot(max(float(observed.mean()) * 2 * weeks, 1.0))


def simulate_inventory(
    demand_series: np.ndarray,
    rop: float | np.ndarray,
    starting_inventory: float,
    lead_time_weeks: int,
    unit_holding_cost: float,
    unit_stockout_cost: float,
    order_qty: float | None = None,
) -> SimResult:
    """
    Week-by-week state: receive pipeline arrivals, fulfill demand (lost sales),
    then if inventory position is below ROP, place a fixed lot arriving after L weeks.
    ``rop`` is one value, or one per week when the forecast is refreshed. Week t's value
    is used after week t's demand is known.

    Set order_qty via fixed_lot before the first simulated week. Cost rates
    are validated here and applied separately by simulation_costs().
    """
    d = _demand(demand_series)
    lt = _lead_time(lead_time_weeks)
    _validate_nonnegative(
        starting_inventory=starting_inventory,
        unit_holding_cost=unit_holding_cost, unit_stockout_cost=unit_stockout_cost,
    )
    n = len(d)
    levels = np.asarray(rop, dtype=float)
    if levels.ndim > 1 or not np.isfinite(levels).all() or (levels < 0).any():
        raise ValueError("rop must be finite and nonnegative")
    if levels.ndim == 1 and len(levels) != n:
        raise ValueError("rop needs one value per week")
    levels = np.broadcast_to(levels, (n,))
    if n == 0 and order_qty is None:
        return SimResult(0, 0.0, 0.0, 0, 1.0)
    lot = _lot(order_qty)
    orders = [0.0] * n

    on_hand = float(starting_inventory)
    pipeline: dict[int, float] = {}
    stockout_units = 0.0
    holding_units_weeks = 0.0
    stockout_weeks = 0
    fulfilled_total = 0.0
    demand_total = float(d.sum())

    for t in range(n):
        on_hand += pipeline.pop(t, 0.0)
        dem = float(d[t])
        ship = min(on_hand, dem)
        fulfilled_total += ship
        if dem > ship:
            stockout_units += dem - ship
            stockout_weeks += 1
        on_hand -= ship

        ip = on_hand + sum(pipeline.values())
        if ip < levels[t]:
            orders[t] = lot
            arr = t + lt
            pipeline[arr] = pipeline.get(arr, 0.0) + lot

        holding_units_weeks += on_hand

    sl = fulfilled_total / demand_total if demand_total > 0 else 1.0
    return SimResult(
        weeks=n,
        total_stockout_units=stockout_units,
        total_holding_units_weeks=holding_units_weeks,
        n_stockout_weeks=stockout_weeks,
        service_level=float(sl),
        orders=tuple(orders),
    )


def simulation_costs(
    res: SimResult,
    unit_holding_cost: float,
    unit_stockout_cost: float,
) -> dict[str, float]:
    _validate_nonnegative(unit_holding_cost=unit_holding_cost, unit_stockout_cost=unit_stockout_cost)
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
