"""Подготовка недельных признаков сентимента без утечки из будущего."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import time
from pathlib import Path
from typing import Final
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

CANDIDATE_PATTERNS: Final[tuple[str, ...]] = (
    "data/processed/news/*sentiment*.parquet",
    "data/processed/news/*sentiment*.csv",
    "data/processed/news/*scored*.parquet",
    "data/processed/news/*scored*.csv",
    "data/interim/news/*sentiment*.parquet",
    "data/interim/news/*sentiment*.csv",
    "data/processed/**/*sentiment*.parquet",
    "data/processed/**/*sentiment*.csv",
)

TIMESTAMP_ALIASES: Final[tuple[str, ...]] = (
    "published_at",
    "publish_datetime",
    "published_datetime",
    "publish_date",
    "publication_date",
    "datetime",
    "date",
    "seendate",
)
SOURCE_ALIASES: Final[tuple[str, ...]] = (
    "media_name",
    "source",
    "source_name",
    "domain",
    "media_url",
)
TEXT_ALIASES: Final[tuple[str, ...]] = (
    "title",
    "headline",
    "text",
    "content",
)
SCORE_ALIASES: Final[tuple[str, ...]] = (
    "sentiment_score",
    "finbert_score",
    "signed_sentiment",
    "polarity",
)
LABEL_ALIASES: Final[tuple[str, ...]] = (
    "sentiment_label",
    "finbert_label",
    "label",
    "sentiment",
)
CONFIDENCE_ALIASES: Final[tuple[str, ...]] = (
    "sentiment_confidence",
    "confidence",
    "finbert_confidence",
    "max_probability",
)
POS_PROB_ALIASES: Final[tuple[str, ...]] = (
    "positive_probability",
    "prob_positive",
    "positive_prob",
    "p_positive",
    "positive",
)
NEG_PROB_ALIASES: Final[tuple[str, ...]] = (
    "negative_probability",
    "prob_negative",
    "negative_prob",
    "p_negative",
    "negative",
)
NEU_PROB_ALIASES: Final[tuple[str, ...]] = (
    "neutral_probability",
    "prob_neutral",
    "neutral_prob",
    "p_neutral",
    "neutral",
)

DEFAULT_PREDICTION_CLOCK: Final[time] = time(10, 25)

LEAKAGE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:\bEIA\b|Energy Information Administration|Weekly Petroleum Status Report|"
    r"American Petroleum Institute|\bAPI\b.{0,30}(?:crude|oil|inventor|stock)|"
    r"(?:consensus|analysts?\s+(?:expect|forecast|estimate)).{0,50}(?:inventor|stock)|"
    r"(?:inventor|stock).{0,50}(?:consensus|forecast|estimate))",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class SentimentSchema:
    """Колонки входной таблицы сентимента, определённые по схеме файла."""

    timestamp: str
    source: str | None
    text_columns: tuple[str, ...]
    score: str | None
    label: str | None
    confidence: str | None
    positive_probability: str | None
    negative_probability: str | None
    neutral_probability: str | None


@dataclass(frozen=True)
class SentimentAudit:
    """Краткий аудит входного новостного набора."""

    input_rows: int
    output_rows: int
    duplicate_rows_removed: int
    unreliable_dates_removed: int
    leakage_rows_removed: int
    missing_timestamp_removed: int
    date_only_timestamps: bool
    first_timestamp: str | None
    last_timestamp: str | None
    score_method: str


def _first_existing(columns: pd.Index, aliases: tuple[str, ...]) -> str | None:
    lower_to_original = {str(column).lower(): str(column) for column in columns}
    for alias in aliases:
        if alias.lower() in lower_to_original:
            return lower_to_original[alias.lower()]
    return None


def discover_sentiment_files(root: Path) -> list[Path]:
    """Найти вероятные результаты скоринга сентимента в репозитории."""

    found: set[Path] = set()
    for pattern in CANDIDATE_PATTERNS:
        found.update(path for path in root.glob(pattern) if path.is_file())
    return sorted(found)


def read_table(path: Path) -> pd.DataFrame:
    """Прочитать CSV или parquet с результатами сентимента."""

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    msg = f"Неподдерживаемый формат: {path}"
    raise ValueError(msg)


def infer_sentiment_schema(frame: pd.DataFrame) -> SentimentSchema:
    """Определить типичные названия колонок без жёсткой привязки к одному файлу."""

    timestamp = _first_existing(frame.columns, TIMESTAMP_ALIASES)
    if timestamp is None:
        msg = (
            "Не найдена колонка времени публикации. Ожидалась одна из: "
            f"{', '.join(TIMESTAMP_ALIASES)}"
        )
        raise ValueError(msg)

    text_columns = tuple(
        column
        for alias in TEXT_ALIASES
        if (column := _first_existing(frame.columns, (alias,))) is not None
    )
    return SentimentSchema(
        timestamp=timestamp,
        source=_first_existing(frame.columns, SOURCE_ALIASES),
        text_columns=text_columns,
        score=_first_existing(frame.columns, SCORE_ALIASES),
        label=_first_existing(frame.columns, LABEL_ALIASES),
        confidence=_first_existing(frame.columns, CONFIDENCE_ALIASES),
        positive_probability=_first_existing(frame.columns, POS_PROB_ALIASES),
        negative_probability=_first_existing(frame.columns, NEG_PROB_ALIASES),
        neutral_probability=_first_existing(frame.columns, NEU_PROB_ALIASES),
    )


def _label_to_score(series: pd.Series) -> pd.Series:
    mapping = {
        "positive": 1.0,
        "pos": 1.0,
        "bullish": 1.0,
        "negative": -1.0,
        "neg": -1.0,
        "bearish": -1.0,
        "neutral": 0.0,
        "neu": 0.0,
    }
    return series.astype("string").str.lower().str.strip().map(mapping).astype(float)


def _score_sentiment(
    frame: pd.DataFrame,
    schema: SentimentSchema,
) -> tuple[pd.Series, str]:
    if schema.positive_probability and schema.negative_probability:
        positive = pd.to_numeric(frame[schema.positive_probability], errors="coerce")
        negative = pd.to_numeric(frame[schema.negative_probability], errors="coerce")
        return positive - negative, "P(positive) - P(negative)"

    if schema.score is not None:
        score = pd.to_numeric(frame[schema.score], errors="coerce")
        return score, schema.score

    if schema.label is not None:
        score = _label_to_score(frame[schema.label])
        if score.notna().any():
            return score, f"label {schema.label} -> -1/0/+1"

    msg = (
        "Не удалось получить числовой сентимент. Нужны вероятности positive/negative, "
        "числовой sentiment_score или метка positive/neutral/negative."
    )
    raise ValueError(msg)


def _is_date_only(series: pd.Series) -> bool:
    non_null = series.dropna()
    if non_null.empty:
        return True
    return bool(
        (
            (non_null.dt.hour == 0)
            & (non_null.dt.minute == 0)
            & (non_null.dt.second == 0)
        ).all(),
    )


def _localize_timestamp(series: pd.Series, source_timezone: str) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", utc=False)
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert("UTC")
    timezone = ZoneInfo(source_timezone)
    localized = parsed.dt.tz_localize(
        timezone,
        ambiguous="NaT",
        nonexistent="NaT",
    )
    return localized.dt.tz_convert("UTC")


def _combined_text(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    if not columns:
        return pd.Series("", index=frame.index, dtype="string")
    text = frame[columns[0]].fillna("").astype(str)
    for column in columns[1:]:
        text = text + " " + frame[column].fillna("").astype(str)
    return text


def _remove_unreliable_dates(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if "date_source" not in frame.columns:
        return frame, 0
    unreliable = frame["date_source"].astype("string").str.lower().eq("unreliable")
    return frame.loc[~unreliable].copy(), int(unreliable.sum())


def _remove_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if "duplicate_of" in frame.columns:
        duplicate = frame["duplicate_of"].notna()
        return frame.loc[~duplicate].copy(), int(duplicate.sum())
    if "text_hash" not in frame.columns:
        return frame, 0

    before = len(frame)
    deduplicated = frame.sort_values("_published_at_utc").drop_duplicates(
        "text_hash",
        keep="first",
    )
    return deduplicated, before - len(deduplicated)


def _normalized_labels(frame: pd.DataFrame, schema: SentimentSchema) -> pd.Series:
    if schema.label is not None:
        return frame[schema.label].astype("string").str.lower().str.strip()

    if schema.positive_probability and schema.negative_probability:
        columns = [schema.negative_probability]
        labels = ["negative"]
        if schema.neutral_probability:
            columns.append(schema.neutral_probability)
            labels.append("neutral")
        columns.append(schema.positive_probability)
        labels.append("positive")

        probabilities = frame[columns].apply(pd.to_numeric, errors="coerce")
        normalized = pd.Series(pd.NA, index=frame.index, dtype="string")
        valid = probabilities.notna().any(axis=1)
        if valid.any():
            matrix = probabilities.loc[valid].fillna(-np.inf).to_numpy()
            normalized.loc[valid] = np.asarray(labels, dtype=object)[
                np.argmax(matrix, axis=1)
            ]
        return normalized

    return pd.Series(
        np.select(
            [frame["_sentiment_score"] > 0, frame["_sentiment_score"] < 0],
            ["positive", "negative"],
            default="neutral",
        ),
        index=frame.index,
        dtype="string",
    )


def normalize_sentiment(
    frame: pd.DataFrame,
    *,
    source_timezone: str = "UTC",
    remove_direct_leakage: bool = True,
) -> tuple[pd.DataFrame, SentimentSchema, SentimentAudit]:
    """Очистить результаты сентимента и привести их к единой схеме."""

    schema = infer_sentiment_schema(frame)
    data = frame.copy()
    input_rows = len(data)

    raw_parsed = pd.to_datetime(data[schema.timestamp], errors="coerce", utc=False)
    date_only = _is_date_only(raw_parsed)
    if date_only:
        data["_publication_date"] = raw_parsed.dt.date

    timestamps = _localize_timestamp(data[schema.timestamp], source_timezone)
    missing_timestamp = int(timestamps.isna().sum())
    data["_published_at_utc"] = timestamps
    data = data[data["_published_at_utc"].notna()].copy()

    data, unreliable_removed = _remove_unreliable_dates(data)
    data, duplicate_removed = _remove_duplicates(data)

    combined_text = _combined_text(data, schema.text_columns)
    leakage = combined_text.str.contains(LEAKAGE_PATTERN, na=False)
    leakage_removed = int(leakage.sum())
    data["_direct_leakage"] = leakage
    if remove_direct_leakage:
        data = data.loc[~leakage].copy()

    score, score_method = _score_sentiment(data, schema)
    data["_sentiment_score"] = score
    data = data[data["_sentiment_score"].notna()].copy()
    data["_sentiment_label"] = _normalized_labels(data, schema)

    if schema.confidence is not None:
        data["_sentiment_confidence"] = pd.to_numeric(
            data[schema.confidence],
            errors="coerce",
        )

    first = data["_published_at_utc"].min() if not data.empty else None
    last = data["_published_at_utc"].max() if not data.empty else None
    audit = SentimentAudit(
        input_rows=input_rows,
        output_rows=len(data),
        duplicate_rows_removed=duplicate_removed,
        unreliable_dates_removed=unreliable_removed,
        leakage_rows_removed=leakage_removed if remove_direct_leakage else 0,
        missing_timestamp_removed=missing_timestamp,
        date_only_timestamps=date_only,
        first_timestamp=first.isoformat() if first is not None else None,
        last_timestamp=last.isoformat() if last is not None else None,
        score_method=score_method,
    )
    return data, schema, audit


def _release_cutoffs(
    release_dates: pd.Series,
    *,
    prediction_clock: time,
) -> pd.Series:
    eastern = ZoneInfo("America/New_York")
    normalized = pd.to_datetime(release_dates).dt.normalize()
    local = normalized.map(
        lambda value: pd.Timestamp.combine(
            value.date(),
            prediction_clock,
        ).tz_localize(eastern),
    )
    return local.dt.tz_convert("UTC")


def build_weekly_sentiment_features(
    sentiment: pd.DataFrame,
    release_dates: pd.Series,
    *,
    prediction_clock: time = DEFAULT_PREDICTION_CLOCK,
    date_only_news: bool,
    source_column: str | None = None,
) -> pd.DataFrame:
    """Агрегировать сентимент между последовательными публикациями EIA."""

    releases = pd.DataFrame(
        {"release_date": pd.to_datetime(release_dates)},
    ).sort_values("release_date")
    releases = releases.drop_duplicates("release_date").reset_index(drop=True)

    if date_only_news:
        releases["_cutoff_date"] = releases["release_date"].dt.date
        releases["_start_date"] = releases["_cutoff_date"].shift(1)
        releases.loc[0, "_start_date"] = (
            releases.loc[0, "release_date"] - pd.Timedelta(days=7)
        ).date()
    else:
        releases["_cutoff"] = _release_cutoffs(
            releases["release_date"],
            prediction_clock=prediction_clock,
        )
        releases["_start"] = releases["_cutoff"].shift(1)
        releases.loc[0, "_start"] = releases.loc[0, "_cutoff"] - pd.Timedelta(days=7)

    rows: list[dict[str, float | int | pd.Timestamp]] = []
    for _, release in releases.iterrows():
        if date_only_news:
            publication_date = sentiment["_publication_date"]
            mask = (publication_date >= release["_start_date"]) & (
                publication_date < release["_cutoff_date"]
            )
        else:
            mask = (sentiment["_published_at_utc"] >= release["_start"]) & (
                sentiment["_published_at_utc"] < release["_cutoff"]
            )

        week = sentiment.loc[mask]
        score = week["_sentiment_score"]
        labels = week["_sentiment_label"]
        news_count = len(week)

        if date_only_news:
            first_observed = sentiment["_publication_date"].min()
            last_observed = sentiment["_publication_date"].max()
            observable = release["_start_date"] >= first_observed and release[
                "_cutoff_date"
            ] <= last_observed + pd.Timedelta(days=1)
        else:
            first_observed = sentiment["_published_at_utc"].min()
            last_observed = sentiment["_published_at_utc"].max()
            observable = release["_start"] >= first_observed and release[
                "_cutoff"
            ] <= last_observed + pd.Timedelta(days=1)

        row: dict[str, float | int | pd.Timestamp] = {
            "release_date": release["release_date"],
            "news_observable": int(observable),
            "news_count": news_count,
            "has_news": int(news_count > 0),
            "sentiment_mean": float(score.mean()) if news_count else 0.0,
            "sentiment_median": float(score.median()) if news_count else 0.0,
            "sentiment_std": float(score.std(ddof=0)) if news_count else 0.0,
            "sentiment_sum": float(score.sum()) if news_count else 0.0,
            "sentiment_abs_mean": float(score.abs().mean()) if news_count else 0.0,
            "positive_share": (
                float(labels.eq("positive").mean()) if news_count else 0.0
            ),
            "negative_share": (
                float(labels.eq("negative").mean()) if news_count else 0.0
            ),
            "neutral_share": float(labels.eq("neutral").mean()) if news_count else 0.0,
        }
        if source_column is not None and source_column in week.columns:
            row["source_count"] = int(week[source_column].nunique(dropna=True))
        else:
            row["source_count"] = 0
        if "_sentiment_confidence" in week.columns:
            row["sentiment_confidence_mean"] = (
                float(week["_sentiment_confidence"].mean()) if news_count else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)
