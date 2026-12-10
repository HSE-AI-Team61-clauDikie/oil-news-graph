"""Запуск M0/M1 для конечной цели inventory surprise."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from datetime import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.baseline_regression import (  # noqa: E402
    SplitConfig,
    merge_sentiment,
    run_experiment,
    save_result,
)
from models.sentiment_features import (  # noqa: E402
    build_weekly_sentiment_features,
    discover_sentiment_files,
    normalize_sentiment,
    read_table,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weekly-frame",
        type=Path,
        default=Path("eda/data/derived/weekly_frame.parquet"),
    )
    parser.add_argument(
        "--sentiment-path",
        type=Path,
        default=None,
        help=(
            "CSV/parquet с результатами скоринга коллег. "
            "Если не задан, ищется автоматически."
        ),
    )
    parser.add_argument("--sentiment-timezone", default="UTC")
    parser.add_argument("--train-end", default="2022-12-31")
    parser.add_argument("--validation-end", default="2024-12-31")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/interim/baseline_regression"),
    )
    parser.add_argument(
        "--keep-direct-leakage",
        action="store_true",
        help=(
            "Не удалять новости с прямыми упоминаниями EIA/API/consensus. "
            "Для M1 не рекомендуется."
        ),
    )
    return parser.parse_args()


def _resolve_sentiment_path(path: Path | None) -> Path:
    if path is not None:
        if not path.exists():
            msg = f"Файл сентимента не найден: {path}"
            raise FileNotFoundError(msg)
        return path
    candidates = discover_sentiment_files(ROOT)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        msg = (
            "Файл сентимента не найден автоматически. Запусти скоринг коллег или "
            "передай --sentiment-path PATH."
        )
        raise FileNotFoundError(msg)
    formatted = "\n".join(f"  - {candidate}" for candidate in candidates)
    msg = (
        "Найдено несколько файлов сентимента. Чтобы не выбрать неверный результат, "
        f"передай --sentiment-path явно:\n{formatted}"
    )
    raise ValueError(msg)


def _read_weekly_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, parse_dates=["release_date", "period"])
    msg = f"Неподдерживаемый формат weekly frame: {path}"
    raise ValueError(msg)


def _save_table_with_parquet_fallback(frame: pd.DataFrame, path: Path) -> None:
    try:
        frame.to_parquet(path, index=False)
    except ImportError:
        csv_path = path.with_suffix(".csv")
        frame.to_csv(csv_path, index=False)
        logger.warning(
            "pyarrow недоступен: вместо %s сохранён %s",
            path.name,
            csv_path.name,
        )


def _save_coverage(frame: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    coverage = frame.copy()
    coverage["year"] = pd.to_datetime(coverage["release_date"]).dt.year
    table = coverage.groupby("year").agg(
        weeks=("release_date", "size"),
        observable_weeks=("news_observable", "sum"),
    )
    observable = coverage[coverage["news_observable"].eq(1)]
    observable_stats = observable.groupby("year").agg(
        weeks_with_news=("has_news", "sum"),
        mean_news_count=("news_count", "mean"),
        median_news_count=("news_count", "median"),
        mean_sentiment=("sentiment_mean", "mean"),
    )
    table = table.join(observable_stats, how="left")
    table["share_observable"] = table["observable_weeks"] / table["weeks"]
    table["share_weeks_with_news"] = table["weeks_with_news"] / table[
        "observable_weeks"
    ].replace(0, np.nan)
    table.to_csv(output_dir / "sentiment_coverage_by_year.csv")
    return table


def _plot_results(
    merged: pd.DataFrame,
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    coefficients: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(predictions["release_date"], predictions["surprise_mmbbl"], label="Факт")
    ax.plot(predictions["release_date"], predictions["m0_ridge"], label="M0 Ridge")
    ax.plot(predictions["release_date"], predictions["m1_ridge"], label="M1 Ridge")
    ax.axhline(0, linewidth=0.8)
    ax.set_title("Inventory surprise: факт и прогноз на проверочном периоде")
    ax.set_ylabel("млн баррелей")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "predictions_test.png", dpi=150)
    plt.close(fig)

    ordered = metrics.sort_values("mae")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(ordered["model"], ordered["mae"])
    ax.set_title("MAE на проверочном периоде")
    ax.set_ylabel("MAE, млн баррелей")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output_dir / "mae_test.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, model in zip(axes, ["m0_ridge", "m1_ridge"], strict=True):
        ax.scatter(predictions["surprise_mmbbl"], predictions[model], alpha=0.7)
        lo = float(
            min(predictions["surprise_mmbbl"].min(), predictions[model].min()),
        )
        hi = float(
            max(predictions["surprise_mmbbl"].max(), predictions[model].max()),
        )
        ax.plot([lo, hi], [lo, hi], linestyle="--")
        ax.set_title(model)
        ax.set_xlabel("Факт")
        ax.set_ylabel("Прогноз")
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.2))
    residual_m0 = predictions["surprise_mmbbl"] - predictions["m0_ridge"]
    residual_m1 = predictions["surprise_mmbbl"] - predictions["m1_ridge"]
    ax.plot(predictions["release_date"], residual_m0, label="M0")
    ax.plot(predictions["release_date"], residual_m1, label="M1")
    ax.axhline(0, linewidth=0.8)
    ax.set_title("Ошибки прогноза во времени")
    ax.set_ylabel("факт − прогноз, млн баррелей")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "residuals_test.png", dpi=150)
    plt.close(fig)

    m1_coef = coefficients[coefficients["model"] == "m1_ridge"].copy()
    m1_coef["abs_coef"] = m1_coef["coefficient_standardized_x"].abs()
    m1_coef = m1_coef.nlargest(15, "abs_coef").sort_values("coefficient_standardized_x")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(m1_coef["feature"], m1_coef["coefficient_standardized_x"])
    ax.set_title("Крупнейшие коэффициенты M1 Ridge")
    ax.set_xlabel("коэффициент после стандартизации признаков")
    fig.tight_layout()
    fig.savefig(output_dir / "m1_coefficients.png", dpi=150)
    plt.close(fig)

    yearly = merged.copy()
    yearly["year"] = pd.to_datetime(yearly["release_date"]).dt.year
    coverage = yearly.groupby("year")["news_count"].agg(["mean", "median"])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(coverage.index, coverage["mean"], marker="o", label="среднее")
    ax.plot(coverage.index, coverage["median"], marker="o", label="медиана")
    ax.set_title("Покрытие новостями по годам")
    ax.set_ylabel("новостей на окно EIA")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "sentiment_coverage.png", dpi=150)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    if not args.weekly_frame.exists():
        msg = (
            f"Не найден {args.weekly_frame}. Сначала выполни "
            "eda/notebooks/07_weekly_frame.ipynb."
        )
        raise FileNotFoundError(msg)

    sentiment_path = _resolve_sentiment_path(args.sentiment_path)
    weekly = _read_weekly_frame(args.weekly_frame)
    raw_sentiment = read_table(sentiment_path)
    sentiment, schema, audit = normalize_sentiment(
        raw_sentiment,
        source_timezone=args.sentiment_timezone,
        remove_direct_leakage=not args.keep_direct_leakage,
    )
    sentiment_weekly = build_weekly_sentiment_features(
        sentiment,
        weekly["release_date"],
        prediction_clock=time(10, 25),
        date_only_news=audit.date_only_timestamps,
        source_column=schema.source,
    )
    merged = merge_sentiment(weekly, sentiment_weekly)

    split_config = SplitConfig(
        train_end=args.train_end,
        validation_end=args.validation_end,
    )
    result = run_experiment(merged, split_config=split_config)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _save_table_with_parquet_fallback(
        sentiment_weekly,
        args.output_dir / "sentiment_weekly_features.parquet",
    )
    _save_table_with_parquet_fallback(
        merged,
        args.output_dir / "model_frame.parquet",
    )
    save_result(result, args.output_dir)
    coverage = _save_coverage(sentiment_weekly, args.output_dir)
    _plot_results(
        merged,
        result.metrics,
        result.predictions,
        result.coefficients,
        args.output_dir,
    )

    metadata = {
        "sentiment_path": str(sentiment_path),
        "sentiment_schema": asdict(schema),
        "sentiment_audit": asdict(audit),
        "split": asdict(split_config),
        "selected_alphas": result.selected_alphas,
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("\nСентимент:")
    logger.info("%s", json.dumps(asdict(audit), indent=2, ensure_ascii=False))
    logger.info("\nПокрытие по годам:")
    logger.info("%s", coverage.round(3).to_string())
    logger.info("\nМетрики:")
    logger.info("%s", result.metrics.round(4).to_string(index=False))
    logger.info("\nПарное сравнение M1 и M0:")
    logger.info("%s", result.comparison.round(4).to_string(index=False))
    logger.info("\nРезультаты сохранены в %s", args.output_dir)


if __name__ == "__main__":
    main()
