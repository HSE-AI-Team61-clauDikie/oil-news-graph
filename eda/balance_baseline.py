"""Сравнить линейную M0 с M0 и опубликованным балансом нефти."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from monday_baseline import ARCHIVE_END, ARCHIVE_START, WEEK, monday_releases
from sklearn.linear_model import LinearRegression

from models.baseline_regression import (
    ACTUAL_TARGET,
    M0_FEATURES,
    SURPRISE_TARGET,
    SplitConfig,
    _fit_regression,
    _predict_regression,
    regression_metrics,
    split_frame,
)

BALANCE = "approx_crude_balance_mmbbl"
TARGETS = (ACTUAL_TARGET, SURPRISE_TARGET)
INPUTS = Path(__file__).with_name("inputs")
logger = logging.getLogger(__name__)


def data_dir(description: str | None) -> Path:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=Path, default=Path("eda/data"))
    return parser.parse_args().data_dir


def load_weeks(root: Path, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    releases = pd.read_parquet(
        root / "derived/weekly_frame.parquet",
        columns=["period", "release_date", *TARGETS, *extra],
    )
    weeks = monday_releases(releases)
    monday = weeks["forecast_monday"]
    complete = (monday - WEEK).ge(ARCHIVE_START) & (monday - pd.Timedelta(days=1)).le(
        ARCHIVE_END
    )
    return weeks.loc[complete].copy()


def add_balance(weeks: pd.DataFrame, root: Path) -> pd.DataFrame:
    eia = pd.read_parquet(
        root / "processed/eia/eia_weekly_features.parquet", columns=["period", BALANCE]
    )
    # Use the full calendar for lookup, including weeks outside the scoring window.
    releases = pd.read_parquet(
        root / "derived/weekly_frame.parquet", columns=["period", "release_date"]
    )
    history = releases.merge(eia, on="period", validate="one_to_one")
    history = history.dropna(subset=[BALANCE]).sort_values(["release_date", "period"])
    history["balance_release_date"] = history["release_date"].astype(
        weeks["forecast_monday"].dtype
    )
    return pd.merge_asof(
        weeks.sort_values("forecast_monday"),
        history[["balance_release_date", BALANCE]],
        left_on="forecast_monday",
        right_on="balance_release_date",
        allow_exact_matches=False,
    )


def compare(weeks: pd.DataFrame, features: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        split = split_frame(weeks.dropna(subset=[target]), SplitConfig())
        development = pd.concat(
            [split["train"], split["validation"]], ignore_index=True
        )
        test = split["test"]
        actual = test[target].to_numpy(dtype=float)
        for name, columns in features.items():
            model = _fit_regression(development, columns, target, LinearRegression())
            predicted = _predict_regression(model, test, columns)
            rows.append(
                {
                    "target": target,
                    "model": name,
                    "n": len(test),
                    "mae": regression_metrics(actual, predicted)["mae"],
                    "correct_signs": int(np.sum(np.sign(actual) == np.sign(predicted))),
                }
            )
    return pd.DataFrame(rows)


def show_results(results: pd.DataFrame) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("%s", results.to_string(index=False, float_format="%.6f"))


def main() -> None:
    root = data_dir(__doc__)
    weeks = add_balance(load_weeks(root), root)
    show_results(
        compare(weeks, {"M0": M0_FEATURES, "M0 + balance": (*M0_FEATURES, BALANCE)})
    )


if __name__ == "__main__":
    main()
