import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_comparison_uses_common_weeks_and_excludes_unreleased_training_labels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Проверить окна обучения, метрики по прогнозам и выбор по валидации."""

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "eda"))
    from compare_weekly_news_background import run
    from monday_baseline import HISTORY

    mondays = pd.to_datetime(
        [
            "2021-12-06",
            "2021-12-13",
            "2021-12-20",
            "2021-12-27",
            "2022-01-03",
            "2022-01-10",
            "2022-12-26",
            "2023-01-02",
            "2023-01-09",
            "2023-01-16",
        ],
    )
    index = np.arange(len(mondays))
    release_lags = pd.to_timedelta([2, 2, 2, 7, 2, 2, 7, 2, 2, 2], unit="D")
    weeks = pd.DataFrame(
        {
            "forecast_monday": mondays,
            "forecast_at": (mondays + pd.Timedelta(hours=9)).tz_localize(
                "America/New_York"
            ),
            "period": mondays - pd.Timedelta(days=3),
            "release_date": mondays + release_lags,
            "complete_news_window": index < 9,
            "surprise_mmbbl": index % 4 - 1,
            "log_article_count": np.log1p([2, 1, 0, 0, 1, 0, 0, 2, 0, 0]),
            "direction_mean": [0.0, -1.0, None, None, 1.0, None, None, 0.0, None, None],
            **{name: (index + lag) % 4 for lag, name in enumerate(HISTORY)},
        }
    )
    anchors = mondays.take([0, 0, 1, 4, 7, 7])
    articles = pd.DataFrame(
        {
            "forecast_monday": anchors,
            "publication_day": anchors - pd.to_timedelta([1, 4, 1, 1, 1, 4], unit="D"),
            "direction": [1, -1, -1, 1, 1, -1],
            "status": "scored",
        }
    )
    weeks.to_parquet(tmp_path / "weekly_features.parquet")
    articles.to_parquet(tmp_path / "article_scores.parquet")

    run(tmp_path)

    metrics = pd.read_csv(tmp_path / "weekly_news_metrics.csv").set_index(
        ["split", "model"]
    )
    predictions = pd.read_csv(tmp_path / "weekly_news_predictions.csv")
    for split, train_weeks, test_weeks in [("validation", 3, 3), ("test", 6, 2)]:
        split_metrics = metrics.loc[split]
        split_predictions = predictions.loc[predictions.split.eq(split)]
        assert split_metrics.train_weeks.tolist() == [train_weeks] * 4
        assert split_metrics.weeks.tolist() == [test_weeks] * 4
        assert len(split_predictions) == test_weeks
        actual = split_predictions.surprise_mmbbl
        for model, result in split_metrics.iterrows():
            predicted = split_predictions[model]
            residual = actual - predicted
            assert result.mae_mmbbl == pytest.approx(residual.abs().mean())
            assert result.rmse_mmbbl == pytest.approx(np.sqrt(residual.pow(2).mean()))
            assert result.sign_accuracy == pytest.approx(
                np.sign(actual).eq(np.sign(predicted)).mean()
            )

    summary = json.loads((tmp_path / "weekly_news_summary.json").read_text())
    aggregations = ["M1_direction", "M1_direction_recency"]
    validation_mae = metrics.loc["validation", "mae_mmbbl"].loc[aggregations]
    test_mae = metrics.loc["test", "mae_mmbbl"].loc[aggregations]
    assert summary["complete_weeks"] == 9
    assert summary["changed_weeks"] == 2
    assert summary["selected_on_validation"] == validation_mae.idxmin()
    assert summary["test_mae_delta_weighted_vs_mean_mmbbl"] == pytest.approx(
        test_mae.iloc[1] - test_mae.iloc[0]
    )
