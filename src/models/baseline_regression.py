"""Базовые регрессионные модели M0/M1 для inventory surprise."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET: Final[str] = "surprise_mmbbl"
DATE_COLUMN: Final[str] = "release_date"

M0_FEATURES: Final[tuple[str, ...]] = (
    "actual_lag1",
    "surprise_lag1",
    "cushing_change_lag1",
    "padd3_change_lag1",
    "gasoline_change_lag1",
    "distillate_change_lag1",
    "refinery_util_lag1",
    "refinery_inputs_4w_lag1",
    "cushing_level_lag1",
    "week_sin",
    "week_cos",
)

SENTIMENT_FEATURES: Final[tuple[str, ...]] = (
    "news_count",
    "source_count",
    "has_news",
    "sentiment_mean",
    "sentiment_median",
    "sentiment_std",
    "sentiment_sum",
    "sentiment_abs_mean",
    "positive_share",
    "negative_share",
    "neutral_share",
)

ALPHA_GRID: Final[tuple[float, ...]] = (0.01, 0.1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class SplitConfig:
    """Хронологическое разбиение для чекпоинта."""

    train_end: str = "2022-12-31"
    validation_end: str = "2024-12-31"


@dataclass(frozen=True)
class ExperimentResult:
    """Все результаты одного запуска M0/M1."""

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    validation: pd.DataFrame
    coefficients: pd.DataFrame
    comparison: pd.DataFrame
    selected_alphas: dict[str, float]


def repair_calendar_release_lags(frame: pd.DataFrame) -> pd.DataFrame:
    """Пересчитать лаги факта/таргета по предыдущей отчётной неделе."""

    result = frame.copy()
    needed = {"period", "actual_mmbbl", TARGET}
    if not needed.issubset(result.columns):
        return result
    period = pd.to_datetime(result["period"])
    lookup = (
        result.assign(_period=period)
        .drop_duplicates("_period", keep="last")
        .set_index("_period")
    )
    previous_period = period - pd.Timedelta(days=7)
    result["actual_lag1"] = previous_period.map(lookup["actual_mmbbl"])
    result["surprise_lag1"] = previous_period.map(lookup[TARGET])
    return result


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Добавить циклическую сезонность недели года."""

    result = frame.copy()
    if "period" in result.columns:
        dates = pd.to_datetime(result["period"])
    else:
        dates = pd.to_datetime(result[DATE_COLUMN])
    week = dates.dt.isocalendar().week.astype(float)
    angle = 2.0 * np.pi * week / 52.1775
    result["week_sin"] = np.sin(angle)
    result["week_cos"] = np.cos(angle)
    return result


def merge_sentiment(
    weekly: pd.DataFrame,
    sentiment_weekly: pd.DataFrame,
) -> pd.DataFrame:
    """Присоединить M1-признаки к недельной таблице."""

    base = weekly.copy()
    base[DATE_COLUMN] = pd.to_datetime(base[DATE_COLUMN])
    news = sentiment_weekly.copy()
    news[DATE_COLUMN] = pd.to_datetime(news[DATE_COLUMN])
    result = base.merge(news, on=DATE_COLUMN, how="left", validate="one_to_one")
    for column in SENTIMENT_FEATURES:
        if column not in result.columns:
            result[column] = 0.0
        result[column] = result[column].fillna(0.0)
    if "sentiment_confidence_mean" in result.columns:
        result["sentiment_confidence_mean"] = result[
            "sentiment_confidence_mean"
        ].fillna(0.0)
    result = repair_calendar_release_lags(result)
    return add_calendar_features(result)


def common_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Сформировать одинаковую выборку для M0 и M1."""

    data = frame.copy()
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN])
    required = [DATE_COLUMN, TARGET, *M0_FEATURES]
    missing = [column for column in required if column not in data.columns]
    if missing:
        msg = f"В weekly_frame отсутствуют обязательные колонки: {missing}"
        raise ValueError(msg)
    data = data.dropna(subset=[DATE_COLUMN, TARGET]).sort_values(DATE_COLUMN)
    if "news_observable" in data.columns:
        data = data[data["news_observable"].eq(1)].copy()
    return data.reset_index(drop=True)


def split_frame(
    frame: pd.DataFrame,
    config: SplitConfig,
) -> dict[str, pd.DataFrame]:
    """Разделить данные только по времени."""

    train_end = pd.Timestamp(config.train_end)
    validation_end = pd.Timestamp(config.validation_end)
    if validation_end <= train_end:
        msg = "validation_end должен быть позже train_end"
        raise ValueError(msg)

    dates = pd.to_datetime(frame[DATE_COLUMN])
    parts = {
        "train": frame.loc[dates <= train_end].copy(),
        "validation": frame.loc[(dates > train_end) & (dates <= validation_end)].copy(),
        "test": frame.loc[dates > validation_end].copy(),
    }
    small = {name: len(part) for name, part in parts.items() if len(part) < 10}
    if small:
        msg = f"Слишком мало наблюдений после временного разбиения: {small}"
        raise ValueError(msg)
    return parts


def _pipeline(model: LinearRegression | Ridge) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ],
    )


def _fit_model(
    frame: pd.DataFrame,
    features: tuple[str, ...],
    model: LinearRegression | Ridge,
) -> Pipeline:
    pipe = _pipeline(model)
    pipe.fit(frame[list(features)], frame[TARGET])
    return pipe


def _predict(
    model: Pipeline,
    frame: pd.DataFrame,
    features: tuple[str, ...],
) -> np.ndarray:
    return np.asarray(model.predict(frame[list(features)]), dtype=float)


def _safe_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Метрики прогноза surprise."""

    extreme = np.abs(y_true) > 5.0
    sign_accuracy = float(np.mean(np.sign(y_true) == np.sign(y_pred)))
    return {
        "n": float(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "median_ae": float(median_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": _safe_corr(y_true, y_pred),
        "sign_accuracy": sign_accuracy,
        "extreme_mae_abs_gt_5": (
            float(mean_absolute_error(y_true[extreme], y_pred[extreme]))
            if extreme.any()
            else float("nan")
        ),
        "extreme_n": float(extreme.sum()),
    }


def _choose_alpha(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: tuple[str, ...],
    model_name: str,
) -> tuple[float, pd.DataFrame]:
    rows: list[dict[str, float | str]] = []
    for alpha in ALPHA_GRID:
        model = _fit_model(train, features, Ridge(alpha=alpha))
        pred = _predict(model, validation, features)
        metrics = regression_metrics(validation[TARGET].to_numpy(dtype=float), pred)
        rows.append({"model": model_name, "alpha": alpha, **metrics})
    table = pd.DataFrame(rows).sort_values(["mae", "alpha"]).reset_index(drop=True)
    return float(table.loc[0, "alpha"]), table


def _coefficient_table(
    model: Pipeline,
    features: tuple[str, ...],
    model_name: str,
) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    coefficients = np.asarray(estimator.coef_, dtype=float)
    return pd.DataFrame(
        {
            "model": model_name,
            "feature": list(features),
            "coefficient_standardized_x": coefficients,
        },
    )


def paired_bootstrap_delta_mae(
    y_true: np.ndarray,
    pred_m0: np.ndarray,
    pred_m1: np.ndarray,
    *,
    n_bootstrap: int = 5000,
    seed: int = 61,
) -> pd.DataFrame:
    """Парный bootstrap разницы MAE M1 - M0 на тех же неделях."""

    rng = np.random.default_rng(seed)
    error_m0 = np.abs(y_true - pred_m0)
    error_m1 = np.abs(y_true - pred_m1)
    deltas = np.empty(n_bootstrap, dtype=float)
    n = len(y_true)
    for index in range(n_bootstrap):
        sample = rng.integers(0, n, size=n)
        deltas[index] = error_m1[sample].mean() - error_m0[sample].mean()
    observed = float(error_m1.mean() - error_m0.mean())
    return pd.DataFrame(
        {
            "metric": ["MAE(M1) - MAE(M0)"],
            "observed": [observed],
            "ci_2_5": [float(np.quantile(deltas, 0.025))],
            "ci_97_5": [float(np.quantile(deltas, 0.975))],
            "probability_m1_better": [float(np.mean(deltas < 0))],
            "n_bootstrap": [n_bootstrap],
        },
    )


def _build_predictions(
    test: pd.DataFrame,
    models: dict[str, tuple[Pipeline | None, tuple[str, ...]]],
) -> pd.DataFrame:
    output = test[[DATE_COLUMN, TARGET]].copy()
    output["zero"] = 0.0
    for name, (model, features) in models.items():
        if model is not None:
            output[name] = _predict(model, test, features)
    return output


def run_experiment(
    frame: pd.DataFrame,
    *,
    split_config: SplitConfig | None = None,
) -> ExperimentResult:
    """Обучить нулевой прогноз, M0 и M1 на общем временном разбиении."""

    config = split_config if split_config is not None else SplitConfig()
    data = common_model_frame(frame)
    m1_extra = tuple(
        feature for feature in SENTIMENT_FEATURES if feature in data.columns
    )
    if not m1_extra:
        msg = "В данных нет признаков сентимента для M1"
        raise ValueError(msg)
    m1_features = (*M0_FEATURES, *m1_extra)

    parts = split_frame(data, config)
    train = parts["train"]
    validation = parts["validation"]
    test = parts["test"]

    alpha_m0, validation_m0 = _choose_alpha(train, validation, M0_FEATURES, "m0_ridge")
    alpha_m1, validation_m1 = _choose_alpha(train, validation, m1_features, "m1_ridge")
    validation_table = pd.concat([validation_m0, validation_m1], ignore_index=True)

    development = pd.concat([train, validation], ignore_index=True)
    m0_ols = _fit_model(development, M0_FEATURES, LinearRegression())
    m1_ols = _fit_model(development, m1_features, LinearRegression())
    m0_ridge = _fit_model(development, M0_FEATURES, Ridge(alpha=alpha_m0))
    m1_ridge = _fit_model(development, m1_features, Ridge(alpha=alpha_m1))

    models: dict[str, tuple[Pipeline | None, tuple[str, ...]]] = {
        "m0_ols": (m0_ols, M0_FEATURES),
        "m0_ridge": (m0_ridge, M0_FEATURES),
        "m1_ols": (m1_ols, m1_features),
        "m1_ridge": (m1_ridge, m1_features),
    }
    predictions = _build_predictions(test, models)
    y_true = predictions[TARGET].to_numpy(dtype=float)

    metric_rows = [
        {"model": "zero", **regression_metrics(y_true, predictions["zero"].to_numpy())},
    ]
    metric_rows.extend(
        {
            "model": model_name,
            **regression_metrics(
                y_true,
                predictions[model_name].to_numpy(dtype=float),
            ),
        }
        for model_name in models
    )
    metrics = pd.DataFrame(metric_rows).sort_values("mae").reset_index(drop=True)

    coefficients = pd.concat(
        [
            _coefficient_table(m0_ridge, M0_FEATURES, "m0_ridge"),
            _coefficient_table(m1_ridge, m1_features, "m1_ridge"),
        ],
        ignore_index=True,
    )
    comparison = paired_bootstrap_delta_mae(
        y_true,
        predictions["m0_ridge"].to_numpy(dtype=float),
        predictions["m1_ridge"].to_numpy(dtype=float),
    )
    return ExperimentResult(
        metrics=metrics,
        predictions=predictions,
        validation=validation_table,
        coefficients=coefficients,
        comparison=comparison,
        selected_alphas={"m0_ridge": alpha_m0, "m1_ridge": alpha_m1},
    )


def save_result(result: ExperimentResult, output_dir: Path) -> None:
    """Сохранить табличные результаты в data/interim."""

    output_dir.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(output_dir / "metrics.csv", index=False)
    result.predictions.to_csv(output_dir / "predictions.csv", index=False)
    result.validation.to_csv(output_dir / "ridge_validation.csv", index=False)
    result.coefficients.to_csv(output_dir / "coefficients.csv", index=False)
    result.comparison.to_csv(output_dir / "m0_m1_delta_mae_bootstrap.csv", index=False)
