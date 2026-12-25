import argparse
import logging
from pathlib import Path

import pandas as pd
from monday_baseline import TARGET, evaluation_frame, score_archive

logger = logging.getLogger(__name__)


def read_corpus(snapshot: Path) -> pd.DataFrame:
    """
    Сверить статьи с флагами качества по коллекции, идентификатору и хешу.

    Parameters:
        - snapshot: распакованный снимок с таблицами новостей и EDA.

    Returns:
        Заголовки и признаки для понедельничного расчёта.
    """

    keys = ["region", "story_id", "text_hash"]
    flags = pd.read_parquet(
        snapshot / "eda/data/derived/news/quality_flags.parquet",
        columns=[*keys, "quality_ok", "topic_inventory_reporting"],
    )
    paths = sorted((snapshot / "data/processed/news").glob("*/oil_news.parquet"))
    columns = [
        "story_id",
        "text_hash",
        "date",
        "publish_date",
        "title",
        "language",
        "url",
    ]
    articles = pd.concat(
        [
            pd.read_parquet(path, columns=columns).assign(region=path.parent.name)
            for path in paths
        ],
        ignore_index=True,
    )
    joined = articles.merge(
        flags,
        on=keys,
        validate="one_to_one",
    )
    if len(joined) != len(flags) or len(joined) != len(articles):
        msg = "Корпус и флаги качества расходятся"
        raise ValueError(msg)
    logger.info("Коллекций %d, статей %d", len(paths), len(joined))
    return joined


def main() -> None:
    """Восстановить входы понедельничных экспериментов из снимка."""

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eda/data/derived/monday_baseline"),
    )
    args = parser.parse_args()
    scored = score_archive(read_corpus(args.snapshot))
    releases = pd.read_parquet(
        args.snapshot / "eda/data/derived/weekly_frame.parquet",
        columns=["period", "release_date", "actual_mmbbl", TARGET],
    )
    weeks = evaluation_frame(releases, scored)
    args.output.mkdir(parents=True, exist_ok=True)
    scored.drop(columns=["quality_ok", "topic_inventory_reporting"]).to_parquet(
        args.output / "article_scores.parquet",
        index=False,
    )
    weeks.to_parquet(args.output / "weekly_features.parquet", index=False)
    logger.info("Полных недель %d", weeks.complete_news_window.sum())


if __name__ == "__main__":
    main()
