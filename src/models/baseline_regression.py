"""Базовые модели для surprise, его знака и фактического изменения запасов."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SURPRISE_TARGET: Final[str] = "surprise_mmbbl"
ACTUAL_TARGET: Final[str] = "actual_mmbbl"
DATE_COLUMN: Final[str] = "release_date"

M0_FEATURES: Final[tuple[str, ...]] = (
    "actual_lag1",
    "surprise_lag1",
    "actual_lag2",
    "surprise_lag2",
    "actual_lag3",
    "surprise_lag3",
    "actual_lag4",
    "surprise_lag4",
)

NEWS_COUNT_FEATURES: Final[tuple[str, ...]] = (
    "log_article_count",
    "scored_share",
)

NEWS_DIRECTION_FEATURES: Final[tuple[str, ...]] = ("direction_mean",)

ALPHA_GRID: Final[tuple[float, ...]] = (
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
    1000.0,
    10000.0,
)
C_GRID: Final[tuple[float, ...]] = (0.01, 0.1, 1.0, 10.0, 100.0)
BOOTSTRAP_SAMPLES: Final[int] = 5000
BOOTSTRAP_SEED: Final[int] = 61

SelectionMetric = Literal["sign_accuracy", "mae"]


@dataclass(frozen=True)
class SplitConfig:
    """Хронологическое разбиение без перемешивания."""

    train_end: str = "2022-12-31"
    validation_end: str = "2024-12-31"


@dataclass(frozen=True)
class RegressionExperimentResult:
    """Результаты регрессии одного целевого показателя."""

    target: str
    selection_metric: SelectionMetric
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    validation: pd.DataFrame
    coefficients: pd.DataFrame
    comparison: pd.DataFrame
    selected_alphas: dict[str, float]


@dataclass(frozen=True)
class SignExperimentResult:
    """Результаты отдельной классификации знака surprise."""

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    validation: pd.DataFrame
    coefficients: pd.DataFrame
    comparison: pd.DataFrame
    selected_cs: dict[str, float]
    majority_class: int


def _all_feature_sets() -> dict[str, tuple[str, ...]]:
    counts = (*M0_FEATURES, *NEWS_COUNT_FEATURES)
    full = (*counts, *NEWS_DIRECTION_FEATURES)
    return {
        "m0": M0_FEATURES,
        "m1_counts": counts,
        "m1_full": full,
    }


def common_model_frame(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Сформировать общую выборку для всех моделей одного таргета."""

    data = frame.copy()
    required = (
        DATE_COLUMN,
        target,
        *M0_FEATURES,
        *NEWS_COUNT_FEATURES,
        *NEWS_DIRECTION_FEATURES,
    )
    missing = [column for column in required if column not in data.columns]
    if missing:
        msg = f"В monday baseline отсутствуют обязательные колонки: {missing}"
        raise ValueError(msg)

    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN])
    if "complete_news_window" in data.columns:
        complete = data["complete_news_window"].fillna(value=False).astype(bool)
        data = data.loc[complete].copy()
    data = data.dropna(subset=[DATE_COLUMN, target]).sort_values(DATE_COLUMN)
    return data.reset_index(drop=True)


def split_frame(
    frame: pd.DataFrame,
    config: SplitConfig,
) -> dict[str, pd.DataFrame]:
    """Разделить наблюдения строго по времени."""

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


def _regression_pipeline(model: LinearRegression | Ridge) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ],
    )


def _fit_regression(
    frame: pd.DataFrame,
    features: tuple[str, ...],
    target: str,
    model: LinearRegression | Ridge,
) -> Pipeline:
    pipe = _regression_pipeline(model)
    pipe.fit(frame[list(features)], frame[target])
    return pipe


def _predict_regression(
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
    """Посчитать метрики величины и знака регрессионного прогноза."""

    extreme = np.abs(y_true) > 5.0
    return {
        "n": float(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "median_ae": float(median_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": _safe_corr(y_true, y_pred),
        "sign_accuracy": float(np.mean(np.sign(y_true) == np.sign(y_pred))),
        "extreme_mae_abs_gt_5": (
            float(mean_absolute_error(y_true[extreme], y_pred[extreme]))
            if extreme.any()
            else float("nan")
        ),
        "extreme_n": float(extreme.sum()),
    }


def _sort_validation(
    table: pd.DataFrame,
    selection_metric: SelectionMetric,
) -> pd.DataFrame:
    if selection_metric == "sign_accuracy":
        return table.sort_values(
            ["sign_accuracy", "mae", "alpha"],
            ascending=[False, True, True],
        ).reset_index(drop=True)
    return table.sort_values(["mae", "alpha"]).reset_index(drop=True)


def _ridge_validation_row(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: tuple[str, ...],
    target: str,
    model_name: str,
    alpha: float,
) -> dict[str, float | str]:
    model = _fit_regression(train, features, target, Ridge(alpha=alpha))
    prediction = _predict_regression(model, validation, features)
    metrics = regression_metrics(
        validation[target].to_numpy(dtype=float),
        prediction,
    )
    return {"model": model_name, "alpha": alpha, **metrics}


def _choose_alpha(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: tuple[str, ...],
    target: str,
    selection_metric: SelectionMetric,
    model_name: str,
) -> tuple[float, pd.DataFrame]:
    rows = [
        _ridge_validation_row(
            train,
            validation,
            features,
            target,
            model_name,
            alpha,
        )
        for alpha in ALPHA_GRID
    ]
    table = _sort_validation(pd.DataFrame(rows), selection_metric)
    return float(table.loc[0, "alpha"]), table


def _regression_coefficient_table(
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


def _bootstrap_delta_mae(
    y_true: np.ndarray,
    pred_left: np.ndarray,
    pred_right: np.ndarray,
    left_name: str,
    right_name: str,
) -> pd.DataFrame:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    error_left = np.abs(y_true - pred_left)
    error_right = np.abs(y_true - pred_right)
    deltas = np.empty(BOOTSTRAP_SAMPLES, dtype=float)
    n = len(y_true)
    for index in range(BOOTSTRAP_SAMPLES):
        sample = rng.integers(0, n, size=n)
        deltas[index] = error_right[sample].mean() - error_left[sample].mean()
    observed = float(error_right.mean() - error_left.mean())
    return pd.DataFrame(
        {
            "comparison": [f"{right_name} - {left_name}"],
            "metric": ["mae"],
            "observed_delta": [observed],
            "ci_2_5": [float(np.quantile(deltas, 0.025))],
            "ci_97_5": [float(np.quantile(deltas, 0.975))],
            "probability_right_better": [float(np.mean(deltas < 0))],
            "higher_is_better": [False],
            "n_bootstrap": [BOOTSTRAP_SAMPLES],
        },
    )


def _bootstrap_delta_sign_accuracy(
    y_true: np.ndarray,
    pred_left: np.ndarray,
    pred_right: np.ndarray,
    left_name: str,
    right_name: str,
) -> pd.DataFrame:
    correct_left = np.sign(y_true) == np.sign(pred_left)
    correct_right = np.sign(y_true) == np.sign(pred_right)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    deltas = np.empty(BOOTSTRAP_SAMPLES, dtype=float)
    n = len(y_true)
    for index in range(BOOTSTRAP_SAMPLES):
        sample = rng.integers(0, n, size=n)
        deltas[index] = correct_right[sample].mean() - correct_left[sample].mean()
    observed = float(correct_right.mean() - correct_left.mean())
    return pd.DataFrame(
        {
            "comparison": [f"{right_name} - {left_name}"],
            "metric": ["sign_accuracy"],
            "observed_delta": [observed],
            "ci_2_5": [float(np.quantile(deltas, 0.025))],
            "ci_97_5": [float(np.quantile(deltas, 0.975))],
            "probability_right_better": [float(np.mean(deltas > 0))],
            "higher_is_better": [True],
            "n_bootstrap": [BOOTSTRAP_SAMPLES],
        },
    )


def _regression_comparison(
    y_true: np.ndarray,
    pred_left: np.ndarray,
    pred_right: np.ndarray,
    left_name: str,
    right_name: str,
) -> pd.DataFrame:
    return pd.concat(
        [
            _bootstrap_delta_mae(
                y_true,
                pred_left,
                pred_right,
                left_name,
                right_name,
            ),
            _bootstrap_delta_sign_accuracy(
                y_true,
                pred_left,
                pred_right,
                left_name,
                right_name,
            ),
        ],
        ignore_index=True,
    )


def _build_regression_predictions(
    test: pd.DataFrame,
    models: dict[str, tuple[Pipeline, tuple[str, ...]]],
    target: str,
) -> pd.DataFrame:
    output = test[[DATE_COLUMN, target]].copy()
    output["zero"] = 0.0
    for name, (model, features) in models.items():
        output[name] = _predict_regression(model, test, features)
    return output


def run_regression_experiment(
    frame: pd.DataFrame,
    target: str,
    selection_metric: SelectionMetric,
    *,
    split_config: SplitConfig | None = None,
) -> RegressionExperimentResult:
    """Обучить M0/M1-регрессии для выбранного таргета."""

    config = split_config if split_config is not None else SplitConfig()
    data = common_model_frame(frame, target)
    feature_sets = _all_feature_sets()
    parts = split_frame(data, config)
    train = parts["train"]
    validation = parts["validation"]
    test = parts["test"]

    tuning = {
        prefix: _choose_alpha(
            train,
            validation,
            features,
            target,
            selection_metric,
            f"{prefix}_ridge",
        )
        for prefix, features in feature_sets.items()
    }
    selected_alphas = {
        f"{prefix}_ridge": result[0] for prefix, result in tuning.items()
    }
    validation_table = pd.concat(
        [result[1] for result in tuning.values()],
        ignore_index=True,
    )

    development = pd.concat([train, validation], ignore_index=True)
    model_specs: dict[str, tuple[tuple[str, ...], LinearRegression | Ridge]] = {}
    for prefix, features in feature_sets.items():
        model_specs[f"{prefix}_ols"] = (features, LinearRegression())
        model_specs[f"{prefix}_ridge"] = (
            features,
            Ridge(alpha=selected_alphas[f"{prefix}_ridge"]),
        )
    models = {
        name: (_fit_regression(development, features, target, estimator), features)
        for name, (features, estimator) in model_specs.items()
    }

    predictions = _build_regression_predictions(test, models, target)
    y_true = predictions[target].to_numpy(dtype=float)
    metric_rows = [
        {
            "model": "zero",
            **regression_metrics(y_true, predictions["zero"].to_numpy(dtype=float)),
        },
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
    metrics = pd.DataFrame(metric_rows)
    if selection_metric == "sign_accuracy":
        metrics = metrics.sort_values(
            ["sign_accuracy", "mae"],
            ascending=[False, True],
        )
    else:
        metrics = metrics.sort_values(["mae", "sign_accuracy"], ascending=[True, False])
    metrics = metrics.reset_index(drop=True)

    coefficient_tables = [
        _regression_coefficient_table(
            models[f"{prefix}_ridge"][0],
            features,
            f"{prefix}_ridge",
        )
        for prefix, features in feature_sets.items()
    ]
    coefficients = pd.concat(coefficient_tables, ignore_index=True)

    pairs = (
        ("m0_ridge", "m1_counts_ridge", "M0", "M1 counts"),
        ("m0_ridge", "m1_full_ridge", "M0", "M1 full"),
        ("m1_counts_ridge", "m1_full_ridge", "M1 counts", "M1 full"),
    )
    comparisons = [
        _regression_comparison(
            y_true,
            predictions[left_model].to_numpy(dtype=float),
            predictions[right_model].to_numpy(dtype=float),
            left_name,
            right_name,
        )
        for left_model, right_model, left_name, right_name in pairs
    ]
    comparison = pd.concat(comparisons, ignore_index=True)

    return RegressionExperimentResult(
        target=target,
        selection_metric=selection_metric,
        metrics=metrics,
        predictions=predictions,
        validation=validation_table,
        coefficients=coefficients,
        comparison=comparison,
        selected_alphas=selected_alphas,
    )


def _classifier_pipeline(c_value: float) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=c_value,
                    max_iter=2000,
                    solver="liblinear",
                ),
            ),
        ],
    )


def _binary_sign(values: pd.Series | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return (array > 0).astype(int)


def _fit_classifier(
    frame: pd.DataFrame,
    features: tuple[str, ...],
    c_value: float,
) -> Pipeline:
    model = _classifier_pipeline(c_value)
    model.fit(frame[list(features)], _binary_sign(frame[SURPRISE_TARGET]))
    return model


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    return {
        "n": float(len(y_true)),
        "sign_accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_positive": float(f1_score(y_true, y_pred, zero_division=0)),
        "actual_positive_share": float(np.mean(y_true)),
        "predicted_positive_share": float(np.mean(y_pred)),
    }


def _logit_validation_row(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: tuple[str, ...],
    model_name: str,
    c_value: float,
) -> dict[str, float | str]:
    y_true = _binary_sign(validation[SURPRISE_TARGET])
    model = _fit_classifier(train, features, c_value)
    prediction = np.asarray(model.predict(validation[list(features)]), dtype=int)
    return {
        "model": model_name,
        "c": c_value,
        **_classification_metrics(y_true, prediction),
    }


def _choose_c(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: tuple[str, ...],
    model_name: str,
) -> tuple[float, pd.DataFrame]:
    rows = [
        _logit_validation_row(
            train,
            validation,
            features,
            model_name,
            c_value,
        )
        for c_value in C_GRID
    ]
    table = pd.DataFrame(rows).sort_values(
        ["sign_accuracy", "balanced_accuracy", "c"],
        ascending=[False, False, True],
    )
    table = table.reset_index(drop=True)
    return float(table.loc[0, "c"]), table


def _classifier_coefficient_table(
    model: Pipeline,
    features: tuple[str, ...],
    model_name: str,
) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    coefficients = np.asarray(estimator.coef_[0], dtype=float)
    return pd.DataFrame(
        {
            "model": model_name,
            "feature": list(features),
            "coefficient_standardized_x": coefficients,
        },
    )


def _bootstrap_delta_accuracy(
    y_true: np.ndarray,
    pred_left: np.ndarray,
    pred_right: np.ndarray,
    left_name: str,
    right_name: str,
) -> pd.DataFrame:
    correct_left = y_true == pred_left
    correct_right = y_true == pred_right
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    deltas = np.empty(BOOTSTRAP_SAMPLES, dtype=float)
    n = len(y_true)
    for index in range(BOOTSTRAP_SAMPLES):
        sample = rng.integers(0, n, size=n)
        deltas[index] = correct_right[sample].mean() - correct_left[sample].mean()
    observed = float(correct_right.mean() - correct_left.mean())
    return pd.DataFrame(
        {
            "comparison": [f"{right_name} - {left_name}"],
            "metric": ["sign_accuracy"],
            "observed_delta": [observed],
            "ci_2_5": [float(np.quantile(deltas, 0.025))],
            "ci_97_5": [float(np.quantile(deltas, 0.975))],
            "probability_right_better": [float(np.mean(deltas > 0))],
            "higher_is_better": [True],
            "n_bootstrap": [BOOTSTRAP_SAMPLES],
        },
    )


def run_surprise_sign_experiment(
    frame: pd.DataFrame,
    *,
    split_config: SplitConfig | None = None,
) -> SignExperimentResult:
    """Напрямую предсказать знак surprise логистической регрессией."""

    config = split_config if split_config is not None else SplitConfig()
    data = common_model_frame(frame, SURPRISE_TARGET)
    data = data.loc[data[SURPRISE_TARGET].ne(0)].copy()
    parts = split_frame(data, config)
    train = parts["train"]
    validation = parts["validation"]
    test = parts["test"]
    feature_sets = _all_feature_sets()

    tuning = {
        prefix: _choose_c(
            train,
            validation,
            features,
            f"{prefix}_logit",
        )
        for prefix, features in feature_sets.items()
    }
    selected_cs = {f"{prefix}_logit": result[0] for prefix, result in tuning.items()}
    validation_table = pd.concat(
        [result[1] for result in tuning.values()],
        ignore_index=True,
    )

    development = pd.concat([train, validation], ignore_index=True)
    models = {
        f"{prefix}_logit": (
            _fit_classifier(
                development,
                features,
                selected_cs[f"{prefix}_logit"],
            ),
            features,
        )
        for prefix, features in feature_sets.items()
    }

    y_true = _binary_sign(test[SURPRISE_TARGET])
    majority_class = int(_binary_sign(development[SURPRISE_TARGET]).mean() >= 0.5)
    predictions = test[[DATE_COLUMN, SURPRISE_TARGET]].copy()
    predictions["true_sign"] = y_true
    predictions["majority_sign"] = majority_class
    for name, (model, features) in models.items():
        predictions[name] = np.asarray(
            model.predict(test[list(features)]),
            dtype=int,
        )

    metric_rows = [
        {
            "model": "majority_sign",
            **_classification_metrics(
                y_true,
                predictions["majority_sign"].to_numpy(dtype=int),
            ),
        },
    ]
    metric_rows.extend(
        {
            "model": name,
            **_classification_metrics(
                y_true,
                predictions[name].to_numpy(dtype=int),
            ),
        }
        for name in models
    )
    metrics = pd.DataFrame(metric_rows).sort_values(
        ["sign_accuracy", "balanced_accuracy"],
        ascending=[False, False],
    )
    metrics = metrics.reset_index(drop=True)

    coefficient_tables = [
        _classifier_coefficient_table(
            models[f"{prefix}_logit"][0],
            features,
            f"{prefix}_logit",
        )
        for prefix, features in feature_sets.items()
    ]
    coefficients = pd.concat(coefficient_tables, ignore_index=True)

    pairs = (
        ("m0_logit", "m1_counts_logit", "M0", "M1 counts"),
        ("m0_logit", "m1_full_logit", "M0", "M1 full"),
        ("m1_counts_logit", "m1_full_logit", "M1 counts", "M1 full"),
    )
    comparisons = [
        _bootstrap_delta_accuracy(
            y_true,
            predictions[left_model].to_numpy(dtype=int),
            predictions[right_model].to_numpy(dtype=int),
            left_name,
            right_name,
        )
        for left_model, right_model, left_name, right_name in pairs
    ]
    comparison = pd.concat(comparisons, ignore_index=True)

    return SignExperimentResult(
        metrics=metrics,
        predictions=predictions,
        validation=validation_table,
        coefficients=coefficients,
        comparison=comparison,
        selected_cs=selected_cs,
        majority_class=majority_class,
    )


def save_regression_result(
    result: RegressionExperimentResult,
    output_dir: Path,
) -> None:
    """Сохранить результаты регрессионного эксперимента."""

    output_dir.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(output_dir / "metrics.csv", index=False)
    result.predictions.to_csv(output_dir / "predictions.csv", index=False)
    result.validation.to_csv(output_dir / "ridge_validation.csv", index=False)
    result.coefficients.to_csv(output_dir / "coefficients.csv", index=False)
    result.comparison.to_csv(output_dir / "model_comparisons.csv", index=False)


def save_sign_result(result: SignExperimentResult, output_dir: Path) -> None:
    """Сохранить результаты классификации знака surprise."""

    output_dir.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(output_dir / "metrics.csv", index=False)
    result.predictions.to_csv(output_dir / "predictions.csv", index=False)
    result.validation.to_csv(output_dir / "logit_validation.csv", index=False)
    result.coefficients.to_csv(output_dir / "coefficients.csv", index=False)
    result.comparison.to_csv(output_dir / "model_comparisons.csv", index=False)
