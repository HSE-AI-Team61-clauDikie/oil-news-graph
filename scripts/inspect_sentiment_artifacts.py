"""Аудит готового monday baseline коллег."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models.sentiment_features import (  # noqa: E402
    article_score_audit,
    prepare_monday_weekly_features,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("eda/data/derived/monday_baseline"),
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    weekly_path = args.directory / "weekly_features.parquet"
    article_path = args.directory / "article_scores.parquet"
    if not weekly_path.exists():
        raise FileNotFoundError(weekly_path)

    weekly = pd.read_parquet(weekly_path)
    prepared, audit = prepare_monday_weekly_features(weekly)
    logger.info("weekly_features.parquet")
    logger.info("shape: %s", weekly.shape)
    logger.info("columns: %s", list(weekly.columns))
    logger.info("audit: %s", audit)
    logger.info("prepared rows: %s", len(prepared))

    if not article_path.exists():
        logger.info(
            "\narticle_scores.parquet отсутствует — для обучения он не обязателен.",
        )
        return

    articles = pd.read_parquet(article_path, columns=["status", "direction"])
    status, direction = article_score_audit(articles)
    logger.info("\narticle_scores.parquet")
    logger.info("rows: %s", len(articles))
    logger.info("\nstatus:")
    logger.info("%s", status.to_string(index=False))
    logger.info("\ndirection:")
    logger.info("%s", direction.to_string(index=False))


if __name__ == "__main__":
    main()
