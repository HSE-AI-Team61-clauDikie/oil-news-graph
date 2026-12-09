import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from monday_baseline import DERIVED, HISTORY, evaluate_models, predict_numeric_baseline
from weekly_news_background import run as build_weekly_background


def predict_aggregations(
    train: pd.DataFrame, held_out: pd.DataFrame
) -> dict[str, np.ndarray]:
    """
    Обучить Ridge с разными новостными признаками.

    Parameters:
        - train: обучающие недели;
        - held_out: недели для прогноза.

    Returns:
        Прогнозы трёх моделей Ridge и нулевого бейзлайна.
    """

    counts = [*HISTORY, "log_article_count"]
    predictions = {"zero_surprise": np.zeros(len(held_out))}
    for name, columns in (
        ("M1_count", counts),
        ("M1_direction", [*counts, "direction_mean"]),
        ("M1_direction_recency", [*counts, "direction_recency_weighted"]),
    ):
        predictions[name] = predict_numeric_baseline(
            train,
            held_out,
            columns,
        )
    return predictions


def run(input_dir: Path) -> None:
    """
    Сохранить метрики, прогнозы и итог сравнения агрегаций.

    Parameters:
        - input_dir: каталог результатов понедельничного бейзлайна.
    """

    background = pd.read_parquet(build_weekly_background(input_dir))
    weekly = pd.read_parquet(input_dir / "weekly_features.parquet").merge(
        background[["forecast_monday", "direction_recency_weighted"]],
        on="forecast_monday",
        how="left",
        validate="one_to_one",
    )
    validation_metrics, validation_predictions = evaluate_models(
        weekly,
        predict_aggregations,
        "validation",
    )
    mean_model = "M1_direction"
    weighted_model = "M1_direction_recency"
    validation_mae = validation_metrics.set_index("model").mae_mmbbl
    selected = validation_mae.loc[[mean_model, weighted_model]].idxmin()
    test_metrics, test_predictions = evaluate_models(
        weekly,
        predict_aggregations,
        "test",
    )

    unchanged = np.isclose(
        background.direction_mean.astype(float),
        background.direction_recency_weighted.astype(float),
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    )
    test_mae = test_metrics.set_index("model").mae_mmbbl
    summary = {
        "complete_weeks": len(background),
        "changed_weeks": int((~unchanged).sum()),
        "selected_on_validation": selected,
        "test_mae_delta_weighted_vs_mean_mmbbl": (
            float(test_mae[weighted_model] - test_mae[mean_model])
        ),
    }

    pd.concat([validation_metrics, test_metrics], ignore_index=True).to_csv(
        input_dir / "weekly_news_metrics.csv", index=False
    )
    pd.concat([validation_predictions, test_predictions], ignore_index=True).to_csv(
        input_dir / "weekly_news_predictions.csv", index=False
    )
    (input_dir / "weekly_news_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """Запустить сравнение моделей недельного новостного фона."""

    parser = argparse.ArgumentParser(description="Сравнение агрегаций новостного фона")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DERIVED / "monday_baseline",
        help="Каталог с результатами понедельничного бейзлайна",
    )
    run(parser.parse_args().input_dir)


if __name__ == "__main__":
    main()
