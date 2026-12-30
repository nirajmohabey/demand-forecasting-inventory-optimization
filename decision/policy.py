"""
Inventory decision primitives (weekly buckets).

ROP follows a standard cycle-stock + safety-stock decomposition under a
normal approximation for demand over the lead time.
"""
from __future__ import annotations

import numpy as np


def forecast_error_spread(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Root mean squared error of past forecasts, per week.

    Safety stock covers what the forecast gets wrong. The spread of demand itself is the
    wrong measure: it is too large for a good forecast and too small for a biased one.
    """
    errors = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    if not errors.size or not np.isfinite(errors).all():
        raise ValueError("Forecast errors must be finite and not empty")
    return float(np.sqrt(np.mean(errors**2)))


def safety_stock_normal(
    error_spread_per_week: float,
    lead_time_weeks: float,
    z: float,
) -> float:
    """
    σ_L ≈ σ_week * sqrt(L) for independent weekly forecast errors (normal approx).
    Safety stock = z * σ_L.
    """
    if lead_time_weeks <= 0 or error_spread_per_week < 0:
        return 0.0
    sigma_l = error_spread_per_week * np.sqrt(float(lead_time_weeks))
    return float(z * sigma_l)


def reorder_point(
    mean_demand_per_week: float,
    lead_time_weeks: float,
    error_spread_per_week: float,
    z: float,
) -> float:
    """Reorder point: expected lead-time demand plus z-scored safety stock."""
    cycle = float(mean_demand_per_week) * float(lead_time_weeks)
    ss = safety_stock_normal(error_spread_per_week, lead_time_weeks, z)
    return cycle + ss
