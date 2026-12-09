import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def weekly_background(articles: pd.DataFrame, weeks: pd.DataFrame) -> pd.DataFrame:
    """
    Собрать простой и взвешенный новостной фон для полных недель.

    Parameters:
        - articles: статьи со статусом scored, включая нулевые оценки;
        - weeks: календарь с контрольным средним.

    Returns:
        По одной строке на понедельник с двумя значениями фона.

    Raises:
        ValueError: статья лежит за пределами своего новостного окна.
        AssertionError: простое среднее расходится с контрольным.
    """

    age = (articles.forecast_monday - articles.publication_day.dt.normalize()).dt.days
    if not age.between(1, 7).all():
        msg = "Статья должна быть опубликована за 1–7 дней до forecast_monday"
        raise ValueError(msg)

    half_life_days = 3
    weight = 2 ** (-(age - 1) / half_life_days)
    weekly = (
        articles.assign(weight=weight, weighted_direction=weight * articles.direction)
        .groupby("forecast_monday")
        .agg(
            direction_mean=("direction", "mean"),
            weight=("weight", "sum"),
            weighted_direction=("weighted_direction", "sum"),
        )
    )
    weekly["direction_recency_weighted"] = weekly.weighted_direction / weekly.weight
    complete = weeks.loc[
        weeks.complete_news_window, ["forecast_monday", "direction_mean"]
    ]
    result = complete[["forecast_monday"]].join(
        weekly[["direction_mean", "direction_recency_weighted"]],
        on="forecast_monday",
        validate="one_to_one",
    )
    np.testing.assert_allclose(
        result.direction_mean.astype(float),
        complete.direction_mean.astype(float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
        err_msg="Простое среднее расходится с weekly_features.parquet",
    )
    return result.sort_values("forecast_monday").reset_index(drop=True)


def run(input_dir: Path) -> Path:
    """
    Записать недельный новостной фон рядом с входными таблицами.

    Parameters:
        - input_dir: каталог результатов понедельничного бейзлайна.

    Returns:
        Путь к Parquet с недельным фоном.
    """

    articles = pd.read_parquet(
        input_dir / "article_scores.parquet",
        columns=["forecast_monday", "publication_day", "direction"],
        filters=[("status", "==", "scored")],
    )
    weeks = pd.read_parquet(
        input_dir / "weekly_features.parquet",
        columns=["forecast_monday", "complete_news_window", "direction_mean"],
    )
    output = input_dir / "weekly_news_background.parquet"
    weekly_background(articles, weeks).to_parquet(output, index=False)
    return output


def main() -> None:
    """Запустить расчёт недельного новостного фона."""

    parser = argparse.ArgumentParser(description="Агрегация новостей по понедельникам")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data/derived/monday_baseline",
        help="Каталог с результатами понедельничного бейзлайна",
    )
    run(parser.parse_args().input_dir)


if __name__ == "__main__":
    main()
