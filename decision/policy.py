"""
Inventory decision primitives (weekly buckets).

ROP follows a standard cycle-stock + safety-stock decomposition under a
normal approximation for demand over the lead time.
"""
from __future__ import annotations

import numpy as np


def safety_stock_normal(
    demand_std_per_week: float,
    lead_time_weeks: float,
    z: float,
) -> float:
    """
    σ_L ≈ σ_week * sqrt(L) for independent weekly demands (normal approx).
    Safety stock = z * σ_L.
    """
    if lead_time_weeks <= 0 or demand_std_per_week < 0:
        return 0.0
    sigma_l = demand_std_per_week * np.sqrt(float(lead_time_weeks))
    return float(z * sigma_l)


def reorder_point(
    mean_demand_per_week: float,
    lead_time_weeks: float,
    demand_std_per_week: float,
    z: float,
) -> float:
    """Reorder point: expected lead-time demand plus z-scored safety stock."""
    cycle = float(mean_demand_per_week) * float(lead_time_weeks)
    ss = safety_stock_normal(demand_std_per_week, lead_time_weeks, z)
    return cycle + ss
