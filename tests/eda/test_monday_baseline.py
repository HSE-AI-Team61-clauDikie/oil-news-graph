"""Regression checks for Monday availability and direction of crude flows."""

from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest


@pytest.fixture
def baseline(monkeypatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "eda"))
    import monday_baseline

    return monday_baseline


@pytest.mark.parametrize(
    ("language", "title", "expected"),
    [
        ("en", "U.S. crude oil production rises in May", 1),
        ("en", "U.S. crude exports rise", -1),
        ("en", "U.S. refinery runs fall", 1),
        ("en", "Crude imports in the United States fall", -1),
        ("en", "Oil rises after lifting of ban on US crude exports", 0),
        ("en", "US crude production rises; US crude exports rise", 0),
        ("en", "OPEC cuts oil production at the request of the United States", 0),
        ("en", "U.S. oil production will rise, analysts say", 0),
        ("es", "Exportaciones de petróleo venezolano a EE UU crecen 280%", 0),
        ("es", "Sube la producción de petróleo en Estados Unidos", 1),
        ("ru", "Добыча нефти в США упала", -1),
        ("ar", "ارتفاع صادرات النفط العراقي إلى أمريكا", 0),
        ("ar", "ارتفاع صادرات النفط الأمريكي", -1),
    ],
)
def test_headline_scores_the_domestic_flow(baseline, language, title, expected) -> None:
    item = pd.DataFrame({"language": [language], "title": [title]})
    assert baseline.score_headlines(item).item() == expected


def test_archive_uses_later_document_date_and_earliest_duplicate(baseline) -> None:
    articles = pd.DataFrame(
        {
            "region": "us",
            "story_id": ["dup", "original", "misdated", "report", "foreign"],
            "title": "U.S. crude oil production rises",
            "language": ["en", "en", "en", "en", "zh"],
            "quality_ok": True,
            "topic_inventory_reporting": [False, False, False, True, False],
            "text_hash": ["1", "1", "2", "3", "4"],
            "date": pd.to_datetime(["2024-06-03", *["2024-06-02"] * 4]),
            "publish_date": pd.to_datetime(
                ["2024-06-03", "2024-06-02", "2024-06-03", "2024-06-02", "2024-06-02"]
            ),
        }
    )
    scored = baseline.score_archive(articles)
    assert scored.status.to_list() == [
        "duplicate",
        "scored",
        "scored",
        "inventory_reporting",
        "unsupported_language",
    ]
    monday = baseline.monday_news(scored)
    june_third = monday.loc[pd.Timestamp("2024-06-03")]
    assert june_third.article_count == 2
    assert june_third.scored_count == 1
    assert june_third.direction_mean == 1
    assert june_third.last_news_day == pd.Timestamp("2024-06-02")
    assert monday.loc[pd.Timestamp("2024-06-10"), "scored_count"] == 1


def test_delayed_report_cannot_enter_history_at_monday_cutoff(baseline) -> None:
    releases = pd.DataFrame(
        {
            "release_date": pd.to_datetime(["2023-10-25", "2023-11-15", "2023-11-15"]),
            "period": pd.to_datetime(["2023-10-20", "2023-11-03", "2023-11-10"]),
            "actual_mmbbl": [9.5, 2.5, 1.5],
            "surprise_mmbbl": [2.4, 1.2, 0.3],
        }
    )
    out = baseline.monday_releases(releases).set_index("period")
    week = out.loc[pd.Timestamp("2023-11-10")]
    assert week.forecast_at.isoformat() == "2023-11-13T09:00:00-05:00"
    assert out.loc[pd.Timestamp("2023-11-03"), "forecast_at"].isoformat() == (
        "2023-11-06T09:00:00-05:00"
    )
    assert pd.isna(week.actual_lag1)
    assert pd.isna(week.surprise_lag1)
    assert week.actual_lag3 == 9.5


def test_cushing_uses_last_published_week_before_monday(baseline) -> None:
    from cushing_baseline import add_cushing_stocks

    releases = pd.DataFrame(
        {
            "period": pd.to_datetime(["2025-12-12", "2025-12-19", "2025-12-26"]),
            "release_date": pd.to_datetime(["2025-12-17", "2025-12-29", "2025-12-31"]),
            "actual_mmbbl": [1.0, 2.0, 3.0],
            "surprise_mmbbl": [1.0, 2.0, 3.0],
        }
    )
    eia = releases[["period"]].assign(cushing_stocks_mmbbl=[21.0, 23.0, 31.0])
    frame = add_cushing_stocks(baseline.monday_releases(releases), eia)

    assert pd.isna(frame.cushing_stocks_mmbbl.iloc[0])
    assert frame.cushing_stocks_mmbbl.iloc[1:].to_list() == [21.0, 21.0]
