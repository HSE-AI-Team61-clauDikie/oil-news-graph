"""Тесты подготовки monday baseline коллег."""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.sentiment_features import prepare_monday_weekly_features


def _weekly_frame() -> pd.DataFrame:
    releases = pd.date_range("2020-01-08", periods=12, freq="7D")
    forecast_monday = releases - pd.Timedelta(days=2)
    first_news = forecast_monday - pd.Timedelta(days=7)
    last_news = forecast_monday - pd.Timedelta(days=1)
    return pd.DataFrame(
        {
            "release_date": releases,
            "period": releases - pd.Timedelta(days=5),
            "actual_mmbbl": np.arange(12, dtype=float),
            "surprise_mmbbl": np.arange(12, dtype=float) / 10,
            "forecast_monday": forecast_monday,
            "forecast_at": forecast_monday + pd.Timedelta(hours=9),
            "actual_lag1": np.nan,
            "surprise_lag1": np.nan,
            "actual_lag2": np.nan,
            "surprise_lag2": np.nan,
            "actual_lag3": np.nan,
            "surprise_lag3": np.nan,
            "actual_lag4": np.nan,
            "surprise_lag4": np.nan,
            "article_count": np.full(12, 100.0),
            "scored_count": np.full(12, 60.0),
            "direction_mean": np.zeros(12),
            "first_news_day": first_news,
            "last_news_day": last_news,
            "complete_news_window": [False, *([True] * 11)],
            "log_article_count": np.log(np.full(12, 100.0)),
        },
    )


def test_prepare_filters_incomplete_window() -> None:
    prepared, audit = prepare_monday_weekly_features(_weekly_frame())
    assert len(prepared) == 11
    assert audit.incomplete_windows == 1


def test_prepare_derives_scored_share() -> None:
    prepared, _ = prepare_monday_weekly_features(_weekly_frame())
    assert np.allclose(prepared["scored_share"], 0.6)


def test_prepare_does_not_repair_lags() -> None:
    prepared, _ = prepare_monday_weekly_features(_weekly_frame())
    assert prepared["actual_lag1"].isna().all()
    assert prepared["surprise_lag1"].isna().all()
