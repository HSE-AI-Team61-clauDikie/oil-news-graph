"""Проверить вклад остановок НПЗ США поверх M0 с балансом."""

import pandas as pd
from balance_baseline import (
    BALANCE,
    INPUTS,
    add_balance,
    compare,
    data_dir,
    load_weeks,
    show_results,
)
from monday_baseline import WEEK, week_monday

from models.baseline_regression import M0_FEATURES

OUTAGES = "refinery_outages"


def add_outages(weeks: pd.DataFrame) -> pd.DataFrame:
    events = pd.read_csv(
        INPUTS / "us_refinery_outages.csv", parse_dates=["published_on"]
    )
    # The input contains one dated source for each confirmed episode.
    monday = week_monday(events["published_on"]) + WEEK
    counts = monday.value_counts()
    return weeks.assign(**{OUTAGES: weeks["forecast_monday"].map(counts).fillna(0)})


def main() -> None:
    root = data_dir(__doc__)
    weeks = add_outages(add_balance(load_weeks(root), root))
    baseline = (*M0_FEATURES, BALANCE)
    show_results(
        compare(
            weeks,
            {"M0 + balance": baseline, "M0 + balance + outages": (*baseline, OUTAGES)},
        )
    )


if __name__ == "__main__":
    main()
