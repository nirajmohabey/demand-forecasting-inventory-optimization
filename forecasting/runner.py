"""StatsForecast-backed CV and point forecasts: baselines + MSTL."""
from __future__ import annotations

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, HistoricAverage, MSTL, SeasonalNaive


def _all_models(season_length: int) -> list:
    return [
        HistoricAverage(),
        SeasonalNaive(season_length=season_length),
        MSTL(season_length=[season_length], trend_forecaster=AutoARIMA()),
    ]


def model_names() -> list[str]:
    return ["HistoricAverage", "SeasonalNaive", "MSTL"]


def run_cross_validation(
    df: pd.DataFrame,
    freq: str,
    horizon: int,
    n_windows: int,
    step_size: int,
    season_length: int,
    n_jobs: int = 1,
) -> pd.DataFrame:
    models = _all_models(season_length)
    sf = StatsForecast(models=models, freq=freq, n_jobs=n_jobs)
    return sf.cross_validation(
        df=df,
        h=horizon,
        n_windows=n_windows,
        step_size=step_size,
    )


def fit_forecast(
    df: pd.DataFrame,
    freq: str,
    horizon: int,
    season_length: int,
    n_jobs: int = 1,
) -> pd.DataFrame:
    models = _all_models(season_length)
    sf = StatsForecast(models=models, freq=freq, n_jobs=n_jobs)
    sf.fit(df=df)
    return sf.predict(h=horizon)


def fit_forecast_mstl_only(
    df: pd.DataFrame,
    freq: str,
    horizon: int,
    season_length: int,
    n_jobs: int = 1,
) -> pd.DataFrame:
    models = [MSTL(season_length=[season_length], trend_forecaster=AutoARIMA())]
    sf = StatsForecast(models=models, freq=freq, n_jobs=n_jobs)
    sf.fit(df=df)
    return sf.predict(h=horizon)
