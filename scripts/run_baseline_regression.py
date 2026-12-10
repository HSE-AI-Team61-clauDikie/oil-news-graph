"""Запуск baseline для surprise, его знака и actual_mmbbl."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models.baseline_regression import (  # noqa: E402
    ACTUAL_TARGET,
    SURPRISE_TARGET,
    SplitConfig,
    run_regression_experiment,
    run_surprise_sign_experiment,
    save_regression_result,
    save_sign_result,
)
from models.sentiment_features import prepare_monday_weekly_features  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--monday-features",
        type=Path,
        default=Path("eda/data/derived/monday_baseline/weekly_features.parquet"),
    )
    parser.add_argument("--train-end", default="2022-12-31")
    parser.add_argument("--validation-end", default="2024-12-31")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/interim/baseline_regression"),
    )
    return parser.parse_args()


def _save_coverage(frame: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    coverage = frame.copy()
    coverage["year"] = pd.to_datetime(coverage["release_date"]).dt.year
    table = coverage.groupby("year").agg(
        weeks=("release_date", "size"),
        mean_article_count=("article_count", "mean"),
        median_article_count=("article_count", "median"),
        mean_scored_count=("scored_count", "mean"),
        mean_scored_share=("scored_share", "mean"),
        mean_direction=("direction_mean", "mean"),
        nonzero_direction_weeks=("direction_mean", lambda values: values.ne(0).sum()),
    )
    table.to_csv(output_dir / "monday_coverage_by_year.csv")
    return table


def _plot_surprise_regression(result_dir: Path, predictions: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(
        predictions["release_date"],
        predictions[SURPRISE_TARGET],
        label="Факт",
    )
    ax.plot(predictions["release_date"], predictions["m0_ridge"], label="M0")
    ax.plot(
        predictions["release_date"],
        predictions["m1_full_ridge"],
        label="M1 full",
    )
    ax.axhline(0, linewidth=0.8)
    ax.set_title("Inventory surprise: факт и прогноз")
    ax.set_ylabel("млн баррелей")
    ax.legend()
    fig.tight_layout()
    fig.savefig(result_dir / "predictions_test.png", dpi=150)
    plt.close(fig)


def _plot_actual_regression(result_dir: Path, predictions: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(
        predictions["release_date"],
        predictions[ACTUAL_TARGET],
        label="Факт",
    )
    ax.plot(predictions["release_date"], predictions["m0_ridge"], label="M0")
    ax.plot(
        predictions["release_date"],
        predictions["m1_full_ridge"],
        label="M1 full",
    )
    ax.axhline(0, linewidth=0.8)
    ax.set_title("Фактическое недельное изменение запасов: факт и прогноз")
    ax.set_ylabel("млн баррелей")
    ax.legend()
    fig.tight_layout()
    fig.savefig(result_dir / "predictions_test.png", dpi=150)
    plt.close(fig)


def _plot_sign_accuracy(result_dir: Path, metrics: pd.DataFrame) -> None:
    ordered = metrics.sort_values("sign_accuracy", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(ordered["model"], ordered["sign_accuracy"])
    ax.axhline(0.5, linestyle="--", linewidth=0.8)
    ax.set_ylim(0, 1)
    ax.set_title("Точность прогноза знака surprise")
    ax.set_ylabel("sign accuracy")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(result_dir / "sign_accuracy_test.png", dpi=150)
    plt.close(fig)


def _best_regression_row(
    metrics: pd.DataFrame,
    experiment: str,
    primary_metric: str,
) -> dict[str, float | str]:
    if primary_metric == "sign_accuracy":
        row = metrics.sort_values(
            ["sign_accuracy", "mae"],
            ascending=[False, True],
        ).iloc[0]
    else:
        row = metrics.sort_values(
            ["mae", "sign_accuracy"],
            ascending=[True, False],
        ).iloc[0]
    return {
        "experiment": experiment,
        "best_model": str(row["model"]),
        "primary_metric": primary_metric,
        "sign_accuracy": float(row["sign_accuracy"]),
        "mae": float(row["mae"]),
        "rmse": float(row["rmse"]),
        "r2": float(row["r2"]),
    }


def _best_sign_row(metrics: pd.DataFrame) -> dict[str, float | str]:
    row = metrics.sort_values(
        ["sign_accuracy", "balanced_accuracy"],
        ascending=[False, False],
    ).iloc[0]
    return {
        "experiment": "surprise_sign_classifier",
        "best_model": str(row["model"]),
        "primary_metric": "sign_accuracy",
        "sign_accuracy": float(row["sign_accuracy"]),
        "mae": float("nan"),
        "rmse": float("nan"),
        "r2": float("nan"),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    if not args.monday_features.exists():
        msg = (
            f"Не найден {args.monday_features}. Положи weekly_features.parquet "
            "из архива коллег в eda/data/derived/monday_baseline/."
        )
        raise FileNotFoundError(msg)

    raw = pd.read_parquet(args.monday_features)
    frame, audit = prepare_monday_weekly_features(raw)
    split_config = SplitConfig(
        train_end=args.train_end,
        validation_end=args.validation_end,
    )

    surprise_regression = run_regression_experiment(
        frame,
        SURPRISE_TARGET,
        "sign_accuracy",
        split_config=split_config,
    )
    surprise_sign = run_surprise_sign_experiment(
        frame,
        split_config=split_config,
    )
    actual_regression = run_regression_experiment(
        frame,
        ACTUAL_TARGET,
        "mae",
        split_config=split_config,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output_dir / "model_frame.parquet", index=False)
    surprise_dir = args.output_dir / "surprise_regression"
    sign_dir = args.output_dir / "surprise_sign"
    actual_dir = args.output_dir / "actual_regression"
    save_regression_result(surprise_regression, surprise_dir)
    save_sign_result(surprise_sign, sign_dir)
    save_regression_result(actual_regression, actual_dir)

    coverage = _save_coverage(frame, args.output_dir)
    _plot_surprise_regression(surprise_dir, surprise_regression.predictions)
    _plot_sign_accuracy(sign_dir, surprise_sign.metrics)
    _plot_actual_regression(actual_dir, actual_regression.predictions)

    summary = pd.DataFrame(
        [
            _best_regression_row(
                surprise_regression.metrics,
                "surprise_regression",
                "sign_accuracy",
            ),
            _best_sign_row(surprise_sign.metrics),
            _best_regression_row(
                actual_regression.metrics,
                "actual_regression",
                "mae",
            ),
        ],
    )
    summary.to_csv(args.output_dir / "experiment_summary.csv", index=False)

    metadata = {
        "monday_features": str(args.monday_features),
        "weekly_audit": asdict(audit),
        "split": asdict(split_config),
        "surprise_regression_selected_alphas": (surprise_regression.selected_alphas),
        "surprise_sign_selected_cs": surprise_sign.selected_cs,
        "actual_regression_selected_alphas": actual_regression.selected_alphas,
        "surprise_primary_metric": "sign_accuracy",
        "actual_primary_metric": "mae",
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("\nАудит monday baseline:")
    logger.info("%s", json.dumps(asdict(audit), indent=2, ensure_ascii=False))
    logger.info("\nПокрытие по годам:")
    logger.info("%s", coverage.round(4).to_string())
    logger.info("\nSurprise regression — главное: sign_accuracy:")
    logger.info("%s", surprise_regression.metrics.round(4).to_string(index=False))
    logger.info("\nSurprise sign classifier:")
    logger.info("%s", surprise_sign.metrics.round(4).to_string(index=False))
    logger.info("\nActual regression — главное: MAE:")
    logger.info("%s", actual_regression.metrics.round(4).to_string(index=False))
    logger.info("\nСводка:")
    logger.info("%s", summary.round(4).to_string(index=False))
    logger.info("\nРезультаты сохранены в %s", args.output_dir)


if __name__ == "__main__":
    main()
