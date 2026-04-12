"""Forecast accuracy metrics: MAE, SMAPE, signed bias."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def mae(y: np.ndarray, y_hat: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(y_hat)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(y[mask] - y_hat[mask])))


def smape(y: np.ndarray, y_hat: np.ndarray, eps: float = 1e-6) -> float:
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(y_hat)
    if not mask.any():
        return float("nan")
    num = np.abs(y_hat[mask] - y[mask])
    den = (np.abs(y[mask]) + np.abs(y_hat[mask])) / 2.0 + eps
    return float(np.mean(num / den) * 100.0)


def bias(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Mean signed error: positive => over-forecast on average."""
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(y_hat)
    if not mask.any():
        return float("nan")
    return float(np.mean(y_hat[mask] - y[mask]))


def compare_models(
    cv_df: pd.DataFrame,
    y_col: str,
    model_cols: Iterable[str],
) -> pd.DataFrame:
    rows = []
    for m in model_cols:
        if m not in cv_df.columns:
            continue
        rows.append(
            {
                "model": m,
                "MAE": mae(cv_df[y_col].values, cv_df[m].values),
                "SMAPE": smape(cv_df[y_col].values, cv_df[m].values),
                "bias": bias(cv_df[y_col].values, cv_df[m].values),
            }
        )
    return pd.DataFrame(rows).sort_values("MAE")
