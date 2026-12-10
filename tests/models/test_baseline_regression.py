import numpy as np
import pandas as pd

from models.baseline_regression import (
    M0_FEATURES,
    SplitConfig,
    add_calendar_features,
    merge_sentiment,
    repair_calendar_release_lags,
    run_experiment,
)


def _weekly_frame() -> pd.DataFrame:
    rng = np.random.default_rng(61)
    dates = pd.date_range("2018-01-03", "2026-11-04", freq="W-WED")
    n = len(dates)
    surprise = rng.normal(0, 4, size=n)
    frame = pd.DataFrame(
        {
            "release_date": dates,
            "period": dates - pd.Timedelta(days=5),
            "surprise_mmbbl": surprise,
            "actual_lag1": np.roll(surprise, 1),
            "surprise_lag1": np.roll(surprise, 1),
            "cushing_change_lag1": rng.normal(size=n),
            "padd3_change_lag1": rng.normal(size=n),
            "gasoline_change_lag1": rng.normal(size=n),
            "distillate_change_lag1": rng.normal(size=n),
            "refinery_util_lag1": rng.normal(90, 4, size=n),
            "refinery_inputs_4w_lag1": rng.normal(size=n),
            "cushing_level_lag1": rng.normal(35, 5, size=n),
            "consensus_mmbbl": rng.normal(size=n),
            "api_minus_consensus": rng.normal(size=n),
        },
    )
    frame.loc[0, ["actual_lag1", "surprise_lag1"]] = np.nan
    return frame


def _sentiment_frame(weekly: pd.DataFrame) -> pd.DataFrame:
    signal = np.sign(weekly["surprise_mmbbl"].to_numpy())
    return pd.DataFrame(
        {
            "release_date": weekly["release_date"],
            "news_count": 10,
            "source_count": 4,
            "has_news": 1,
            "sentiment_mean": signal,
            "sentiment_median": signal,
            "sentiment_std": 0.2,
            "sentiment_sum": signal * 10,
            "sentiment_abs_mean": 1.0,
            "positive_share": (signal > 0).astype(float),
            "negative_share": (signal < 0).astype(float),
            "neutral_share": 0.0,
        },
    )


def test_m0_does_not_include_current_consensus_or_api() -> None:
    assert "consensus_mmbbl" not in M0_FEATURES
    assert "api_minus_consensus" not in M0_FEATURES


def test_calendar_features_are_created() -> None:
    frame = add_calendar_features(_weekly_frame())
    assert frame["week_sin"].notna().all()
    assert frame["week_cos"].notna().all()


def test_m0_m1_use_same_test_rows_and_run() -> None:
    weekly = _weekly_frame()
    merged = merge_sentiment(weekly, _sentiment_frame(weekly))
    result = run_experiment(
        merged,
        split_config=SplitConfig(
            train_end="2022-12-31",
            validation_end="2024-12-31",
        ),
    )
    assert set(result.metrics["model"]) == {
        "zero",
        "m0_ols",
        "m0_ridge",
        "m1_ols",
        "m1_ridge",
    }
    assert result.predictions[["m0_ridge", "m1_ridge"]].notna().all().all()
    assert len(result.comparison) == 1
    assert result.selected_alphas["m0_ridge"] > 0
    assert result.selected_alphas["m1_ridge"] > 0


def test_calendar_lag_does_not_jump_over_missing_week() -> None:
    frame = pd.DataFrame(
        {
            "period": pd.to_datetime(["2026-01-02", "2026-01-16"]),
            "actual_mmbbl": [1.0, 3.0],
            "surprise_mmbbl": [0.5, 1.5],
            "actual_lag1": [np.nan, 1.0],
            "surprise_lag1": [np.nan, 0.5],
        },
    )
    repaired = repair_calendar_release_lags(frame)
    assert np.isnan(repaired.loc[1, "actual_lag1"])
    assert np.isnan(repaired.loc[1, "surprise_lag1"])
