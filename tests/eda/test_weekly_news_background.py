from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest


@pytest.fixture
def background(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Импортировать модуль, расположенный рядом со скриптами EDA."""

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "eda"))
    import weekly_news_background

    return weekly_news_background


def test_background_weights_scored_articles_and_keeps_empty_weeks(
    background: ModuleType,
    tmp_path: Path,
) -> None:
    """Проверить фильтр статусов, календарные веса и пропуски."""

    monday = pd.Timestamp("2024-06-03")
    next_monday = monday + pd.Timedelta(weeks=1)
    articles = pd.DataFrame(
        {
            "forecast_monday": monday,
            "publication_day": pd.to_datetime(
                [
                    "2024-06-02 18:30",
                    "2024-05-30 00:00",
                    "2024-05-27 00:00",
                    "2024-06-03 00:00",
                    "2024-06-03 00:00",
                ],
            ),
            "direction": pd.array([1, -1, 0, pd.NA, 1], dtype="Int8"),
            "status": [
                "scored",
                "scored",
                "scored",
                "unsupported_language",
                "duplicate",
            ],
        },
    )
    weeks = pd.DataFrame(
        {
            "forecast_monday": [next_monday, monday, monday - pd.Timedelta(weeks=1)],
            "complete_news_window": [True, True, False],
            "direction_mean": [float("nan"), 0.0, float("nan")],
        },
    )
    articles.to_parquet(tmp_path / "article_scores.parquet")
    weeks.to_parquet(tmp_path / "weekly_features.parquet")

    result = pd.read_parquet(background.run(tmp_path)).set_index("forecast_monday")

    assert result.index.tolist() == [monday, next_monday]
    assert result.loc[monday, "direction_mean"] == 0
    assert result.loc[monday, "direction_recency_weighted"] == pytest.approx(0.5 / 1.75)
    assert result.loc[next_monday].isna().all()


@pytest.mark.parametrize(
    "publication_day",
    [pd.Timestamp("2024-05-26"), pd.Timestamp("2024-06-03"), pd.NaT],
)
def test_background_rejects_dates_outside_news_window(
    background: ModuleType,
    publication_day: pd.Timestamp,
) -> None:
    """Отклонить даты вне семи дней перед прогнозом и пропуски."""

    articles = pd.DataFrame(
        {
            "forecast_monday": [pd.Timestamp("2024-06-03")],
            "publication_day": [publication_day],
            "direction": [1],
        },
    )

    with pytest.raises(ValueError, match="за 1–7 дней"):
        background.weekly_background(articles, pd.DataFrame())
