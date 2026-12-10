"""Проверить вклад остановок НПЗ после публикации API."""

import pandas as pd
from balance_baseline import INPUTS, compare, data_dir, load_weeks, show_results
from refinery_outage_baseline import OUTAGES, add_outages

from models.baseline_regression import SplitConfig

API = "api_mmbbl"
# Corrections corroborated by the release-day reports linked in the write-up.
API_CORRECTIONS = {
    "2025-10-10": 7.362,
    "2026-07-24": -3.296,
    "2026-08-14": -0.328,
}


def check_test_release_dates(weeks: pd.DataFrame) -> None:
    schedule = pd.read_csv(
        INPUTS / "wsb_release_dates_2025_2026.csv",
        parse_dates=["period", "api_release_date"],
    )
    test = weeks.loc[weeks["release_date"].gt(SplitConfig().validation_end)].merge(
        schedule, how="left", on="period", validate="one_to_one"
    )
    known = test["api_release_date"].notna() & test[API].notna()
    ordered = test["forecast_monday"].lt(test["api_release_date"]) & test[
        "api_release_date"
    ].lt(test["release_date"])
    if not (known & ordered).all():
        msg = "Для тестовых недель нужны значения API между понедельником и релизом EIA"
        raise ValueError(msg)


def main() -> None:
    root = data_dir(__doc__)
    weeks = add_outages(load_weeks(root, (API,)))
    check_test_release_dates(weeks)
    weeks[API] = (
        weeks["period"].dt.strftime("%Y-%m-%d").map(API_CORRECTIONS).fillna(weeks[API])
    )
    show_results(compare(weeks, {"API": (API,), "API + outages": (API, OUTAGES)}))


if __name__ == "__main__":
    main()
