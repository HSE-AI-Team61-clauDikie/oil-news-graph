from datetime import time

import numpy as np
import pandas as pd

from models.sentiment_features import (
    build_weekly_sentiment_features,
    infer_sentiment_schema,
    normalize_sentiment,
)


def test_infer_probabilities_and_timestamp() -> None:
    frame = pd.DataFrame(
        {
            "publish_date": ["2026-01-01"],
            "positive_probability": [0.7],
            "negative_probability": [0.1],
            "neutral_probability": [0.2],
        },
    )
    schema = infer_sentiment_schema(frame)
    assert schema.timestamp == "publish_date"
    assert schema.positive_probability == "positive_probability"
    assert schema.negative_probability == "negative_probability"


def test_normalize_removes_duplicates_unreliable_and_direct_leakage() -> None:
    frame = pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
            "title": [
                "Refinery outage cuts supply",
                "Same story repost",
                "EIA crude inventories rose by 5 million barrels",
                "Pipeline maintenance",
            ],
            "sentiment_label": ["negative", "negative", "neutral", "positive"],
            "duplicate_of": [np.nan, 1, np.nan, np.nan],
            "date_source": ["media_cloud", "media_cloud", "media_cloud", "unreliable"],
        },
    )
    normalized, _, audit = normalize_sentiment(frame)
    assert len(normalized) == 1
    assert audit.duplicate_rows_removed == 1
    assert audit.unreliable_dates_removed == 1
    assert audit.leakage_rows_removed == 1
    assert normalized["_sentiment_score"].iloc[0] == -1.0


def test_date_only_news_excludes_release_day() -> None:
    frame = pd.DataFrame(
        {
            "date": ["2026-01-06", "2026-01-07"],
            "sentiment_label": ["negative", "positive"],
            "source": ["a", "b"],
        },
    )
    normalized, schema, audit = normalize_sentiment(frame)
    assert audit.date_only_timestamps is True
    weekly = build_weekly_sentiment_features(
        normalized,
        pd.Series(pd.to_datetime(["2026-01-07"])),
        prediction_clock=time(10, 25),
        date_only_news=True,
        source_column=schema.source,
    )
    assert weekly.loc[0, "news_count"] == 1
    assert weekly.loc[0, "sentiment_mean"] == -1.0


def test_intraday_news_respects_1025_eastern_cutoff() -> None:
    frame = pd.DataFrame(
        {
            "published_at": [
                "2026-01-07T15:20:00Z",
                "2026-01-07T15:30:00Z",
            ],
            "sentiment_label": ["negative", "positive"],
        },
    )
    normalized, schema, audit = normalize_sentiment(frame)
    assert audit.date_only_timestamps is False
    weekly = build_weekly_sentiment_features(
        normalized,
        pd.Series(pd.to_datetime(["2026-01-07"])),
        prediction_clock=time(10, 25),
        date_only_news=False,
        source_column=schema.source,
    )
    # 7 Jan 2026 is EST, so 10:25 ET = 15:25 UTC.
    assert weekly.loc[0, "news_count"] == 1
    assert weekly.loc[0, "sentiment_mean"] == -1.0
