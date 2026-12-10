"""Сравнить M0 и M0 с запасами в Cushing на понедельничной выборке."""

import argparse
import logging
from pathlib import Path

import pandas as pd
from monday_baseline import ARCHIVE_END, ARCHIVE_START, WEEK, monday_releases
from sklearn.linear_model import LinearRegression

from models.baseline_regression import (
    M0_FEATURES,
    SURPRISE_TARGET,
    SplitConfig,
    _fit_regression,
    _predict_regression,
    regression_metrics,
    split_frame,
)

CUSHING = "cushing_stocks_mmbbl"
logger = logging.getLogger(__name__)


def add_cushing_stocks(releases: pd.DataFrame, eia: pd.DataFrame) -> pd.DataFrame:
    """Взять последний известный уровень запасов до понедельника."""
    history = releases[["period", "release_date"]].merge(
        eia[["period", CUSHING]], on="period", validate="one_to_one"
    )
    history = history.dropna(subset=[CUSHING]).sort_values(["release_date", "period"])
    history["cushing_release_date"] = history["release_date"].astype(
        releases["forecast_monday"].dtype
    )
    return pd.merge_asof(
        releases.sort_values("forecast_monday"),
        history[["cushing_release_date", CUSHING]],
        left_on="forecast_monday",
        right_on="cushing_release_date",
        allow_exact_matches=False,
    )


def compare(releases: pd.DataFrame, eia: pd.DataFrame) -> pd.DataFrame:
    """Оценить обе линейные модели на одинаковых неделях."""
    weekly = add_cushing_stocks(monday_releases(releases), eia)
    monday = weekly["forecast_monday"]
    complete = (monday - WEEK).ge(ARCHIVE_START) & (monday - pd.Timedelta(days=1)).le(
        ARCHIVE_END
    )
    samples = weekly.loc[complete].dropna(subset=[SURPRISE_TARGET])
    parts = split_frame(samples, SplitConfig())
    development = pd.concat([parts["train"], parts["validation"]], ignore_index=True)
    if not development[CUSHING].notna().any():
        msg = "В периоде обучения нет опубликованных значений запасов Cushing"
        raise ValueError(msg)
    test = parts["test"]
    actual = test[SURPRISE_TARGET].to_numpy(dtype=float)
    rows = {}
    feature_sets = {"M0": M0_FEATURES, "M0 + Cushing": (*M0_FEATURES, CUSHING)}
    for name, features in feature_sets.items():
        model = _fit_regression(
            development, features, SURPRISE_TARGET, LinearRegression()
        )
        predicted = _predict_regression(model, test, features)
        rows[name] = regression_metrics(actual, predicted)
    return pd.DataFrame.from_dict(rows, orient="index")[["n", "mae", "sign_accuracy"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--releases", type=Path, default=Path("eda/data/derived/weekly_frame.parquet")
    )
    parser.add_argument(
        "--eia",
        type=Path,
        default=Path("eda/data/processed/eia/eia_weekly_features.parquet"),
    )
    args = parser.parse_args()
    releases = pd.read_parquet(
        args.releases,
        columns=["period", "release_date", "actual_mmbbl", SURPRISE_TARGET],
    )
    eia = pd.read_parquet(args.eia, columns=["period", CUSHING])
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("%s", compare(releases, eia).to_string(float_format="%.6f"))


if __name__ == "__main__":
    main()
