"""Тесты двойного baseline: surprise, знак surprise и actual."""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.baseline_regression import (
    ACTUAL_TARGET,
    ALPHA_GRID,
    SURPRISE_TARGET,
    SplitConfig,
    run_regression_experiment,
    run_surprise_sign_experiment,
)


def _model_frame() -> pd.DataFrame:
    rng = np.random.default_rng(61)
    dates = pd.date_range("2018-01-03", periods=470, freq="7D")
    surprise = rng.normal(0.1, 3.0, len(dates))
    actual = 0.6 * surprise + rng.normal(0, 3.0, len(dates))
    frame = pd.DataFrame(
        {
            "release_date": dates,
            SURPRISE_TARGET: surprise,
            ACTUAL_TARGET: actual,
            "complete_news_window": True,
            "log_article_count": rng.normal(8, 0.5, len(dates)),
            "scored_share": rng.uniform(0.5, 0.8, len(dates)),
            "direction_mean": rng.normal(0, 0.001, len(dates)),
        },
    )
    for lag in range(1, 5):
        frame[f"actual_lag{lag}"] = pd.Series(actual).shift(lag)
        frame[f"surprise_lag{lag}"] = pd.Series(surprise).shift(lag)
    return frame


def _split() -> SplitConfig:
    return SplitConfig(
        train_end="2022-12-31",
        validation_end="2024-12-31",
    )


def test_surprise_regression_uses_sign_as_primary_metric() -> None:
    result = run_regression_experiment(
        _model_frame(),
        SURPRISE_TARGET,
        "sign_accuracy",
        split_config=_split(),
    )
    assert result.selection_metric == "sign_accuracy"
    assert "sign_accuracy" in result.metrics.columns
    assert set(result.selected_alphas.values()).issubset(set(ALPHA_GRID))


def test_actual_regression_runs_as_second_target() -> None:
    result = run_regression_experiment(
        _model_frame(),
        ACTUAL_TARGET,
        "mae",
        split_config=_split(),
    )
    assert result.target == ACTUAL_TARGET
    assert ACTUAL_TARGET in result.predictions.columns
    assert "m1_full_ridge" in set(result.metrics["model"])


def test_surprise_sign_classifier_returns_all_models() -> None:
    result = run_surprise_sign_experiment(
        _model_frame(),
        split_config=_split(),
    )
    models = set(result.metrics["model"])
    assert "majority_sign" in models
    assert "m0_logit" in models
    assert "m1_counts_logit" in models
    assert "m1_full_logit" in models


def test_comparisons_include_main_sign_metric() -> None:
    result = run_regression_experiment(
        _model_frame(),
        SURPRISE_TARGET,
        "sign_accuracy",
        split_config=_split(),
    )
    assert "sign_accuracy" in set(result.comparison["metric"])
    comparisons = set(result.comparison["comparison"])
    assert "M1 full - M1 counts" in comparisons
