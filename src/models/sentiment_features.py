"""Подготовка готовых недельных признаков monday baseline коллег."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

REQUIRED_WEEKLY_COLUMNS: Final[tuple[str, ...]] = (
    "release_date",
    "period",
    "actual_mmbbl",
    "surprise_mmbbl",
    "forecast_monday",
    "forecast_at",
    "actual_lag1",
    "surprise_lag1",
    "actual_lag2",
    "surprise_lag2",
    "actual_lag3",
    "surprise_lag3",
    "actual_lag4",
    "surprise_lag4",
    "article_count",
    "scored_count",
    "direction_mean",
    "first_news_day",
    "last_news_day",
    "complete_news_window",
    "log_article_count",
)

ARTICLE_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "status",
    "direction",
)


@dataclass(frozen=True)
class MondayBaselineAudit:
    """Аудит готовой недельной таблицы коллег."""

    input_rows: int
    output_rows: int
    complete_windows: int
    incomplete_windows: int
    first_release: str
    last_release: str
    monday_forecast_share: float
    seven_day_window_share: float
    nonzero_direction_weeks: int
    zero_direction_weeks: int
    mean_article_count: float
    median_article_count: float
    mean_scored_share: float


def _require_columns(frame: pd.DataFrame, required: tuple[str, ...]) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        msg = f"В monday baseline отсутствуют обязательные колонки: {missing}"
        raise ValueError(msg)


def prepare_monday_weekly_features(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, MondayBaselineAudit]:
    """Проверить и подготовить weekly_features.parquet без пересчёта лагов."""

    _require_columns(frame, REQUIRED_WEEKLY_COLUMNS)
    result = frame.copy()
    date_columns = (
        "release_date",
        "period",
        "forecast_monday",
        "forecast_at",
        "first_news_day",
        "last_news_day",
    )
    for column in date_columns:
        result[column] = pd.to_datetime(result[column])

    result["scored_share"] = np.divide(
        result["scored_count"],
        result["article_count"],
        out=np.full(len(result), np.nan, dtype=float),
        where=result["article_count"].to_numpy(dtype=float) > 0,
    )

    complete = result["complete_news_window"].fillna(value=False).astype(bool)
    complete_result = result.loc[complete].copy()

    window_days = (
        complete_result["last_news_day"] - complete_result["first_news_day"]
    ).dt.days + 1
    monday_share = float(
        complete_result["forecast_monday"].dt.weekday.eq(0).mean(),
    )
    seven_day_share = float(window_days.eq(7).mean())
    nonzero_direction = complete_result["direction_mean"].fillna(0.0).ne(0.0)

    audit = MondayBaselineAudit(
        input_rows=len(result),
        output_rows=len(complete_result),
        complete_windows=int(complete.sum()),
        incomplete_windows=int((~complete).sum()),
        first_release=str(complete_result["release_date"].min()),
        last_release=str(complete_result["release_date"].max()),
        monday_forecast_share=monday_share,
        seven_day_window_share=seven_day_share,
        nonzero_direction_weeks=int(nonzero_direction.sum()),
        zero_direction_weeks=int((~nonzero_direction).sum()),
        mean_article_count=float(complete_result["article_count"].mean()),
        median_article_count=float(complete_result["article_count"].median()),
        mean_scored_share=float(complete_result["scored_share"].mean()),
    )
    return complete_result.reset_index(drop=True), audit


def article_score_audit(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Посчитать распределение статусов и направлений article_scores."""

    _require_columns(frame, ARTICLE_REQUIRED_COLUMNS)
    status = (
        frame["status"]
        .astype("string")
        .fillna("<missing>")
        .value_counts(dropna=False)
        .rename_axis("status")
        .reset_index(name="count")
    )
    status["share"] = status["count"] / len(frame)

    direction = (
        frame["direction"]
        .astype("Int64")
        .value_counts(dropna=False)
        .rename_axis("direction")
        .reset_index(name="count")
    )
    direction["share"] = direction["count"] / len(frame)
    return status, direction
