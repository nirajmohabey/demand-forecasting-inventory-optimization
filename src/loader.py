"""Load demand CSV and build train / validation / test splits."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_demand_csv(
    csv_path: str,
    series_id_col: str,
    date_col: str,
    target_col: str,
    encoding: str = "utf-8",
    min_obs_per_series: int = 52,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding=encoding, dtype={series_id_col: str})
    if series_id_col not in df.columns or date_col not in df.columns:
        raise ValueError(
            f"CSV must contain {series_id_col!r} and {date_col!r}; got {list(df.columns)}"
        )
    if target_col not in df.columns:
        raise ValueError(f"CSV must contain target column {target_col!r}")

    out = df[[series_id_col, date_col, target_col]].copy()
    out = out.rename(
        columns={series_id_col: "unique_id", date_col: "ds", target_col: "y"}
    )
    out["ds"] = pd.to_datetime(out["ds"])
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    if (out.isna().any().any() or out["unique_id"].str.strip().eq("").any()
            or not np.isfinite(out["y"]).all() or out["y"].lt(0).any()):
        raise ValueError("Every row requires an ID, date and finite nonnegative demand")
    dup = out.groupby(["unique_id", "ds"]).size()
    dup = dup[dup > 1]
    if len(dup):
        out = out.drop_duplicates(subset=["unique_id", "ds"], keep="last")

    counts = out.groupby("unique_id").size()
    keep = counts[counts >= min_obs_per_series].index
    out = out[out["unique_id"].isin(keep)]
    out = out.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    return out


def temporal_split(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    train_end_date: str | None = None,
    val_end_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    dates = sorted(df["ds"].unique())
    if len(dates) < 8:
        raise ValueError("Not enough distinct dates for train/val/test split")

    if bool(train_end_date) != bool(val_end_date):
        raise ValueError("Specify both end dates or neither")
    if train_end_date and val_end_date:
        t1 = pd.Timestamp(train_end_date)
        t2 = pd.Timestamp(val_end_date)
    else:
        if not (0 < train_frac < train_frac + val_frac < 1):
            raise ValueError("Split fractions must leave three positive windows")
        first = int(train_frac * len(dates))
        second = int((train_frac + val_frac) * len(dates))
        t1 = pd.Timestamp(dates[first - 1])
        t2 = pd.Timestamp(dates[second - 1])

    train = df[df["ds"] <= t1].copy()
    val = df[(df["ds"] > t1) & (df["ds"] <= t2)].copy()
    test = df[df["ds"] > t2].copy()
    if train.empty or val.empty or test.empty:
        raise ValueError("Split dates must leave nonempty training, validation and test periods")
    return train, val, test, t1, t2


def train_validation_frame(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([train, val], ignore_index=True).sort_values(
        ["unique_id", "ds"]
    )
