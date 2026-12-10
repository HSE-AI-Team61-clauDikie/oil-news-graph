"""Проверка файлов сентимента перед запуском M1."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.sentiment_features import (  # noqa: E402
    discover_sentiment_files,
    infer_sentiment_schema,
    read_table,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        type=Path,
        default=None,
        help="Конкретный CSV/parquet с результатами сентимента.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    paths = [args.path] if args.path is not None else discover_sentiment_files(ROOT)
    if not paths:
        logger.info("Файлы сентимента автоматически не найдены.")
        logger.info("Запусти скоринг коллег или передай путь явно: --path ...")
        return

    for path in paths:
        logger.info("\n%s", "=" * 88)
        logger.info("%s", path)
        frame = read_table(path)
        logger.info("строк: %s; колонок: %s", f"{len(frame):,}", len(frame.columns))
        logger.info("колонки:")
        logger.info("  %s", "\n  ".join(map(str, frame.columns)))
        try:
            schema = infer_sentiment_schema(frame)
        except ValueError as exc:
            logger.info("не удалось определить схему: %s", exc)
            continue
        logger.info("\nопределённая схема:")
        logger.info("%s", schema)
        logger.info("\nпропуски по найденным ключевым полям:")
        key_columns = [
            schema.timestamp,
            schema.source,
            schema.score,
            schema.label,
            schema.confidence,
            schema.positive_probability,
            schema.negative_probability,
            schema.neutral_probability,
        ]
        for column in [column for column in key_columns if column is not None]:
            share = frame[column].isna().mean()
            logger.info("  %s: %.1f%%", column, share * 100)

        if "duplicate_of" in frame.columns:
            logger.info(
                "перепечаток по duplicate_of: %s",
                f"{frame['duplicate_of'].notna().sum():,}",
            )
        if "date_source" in frame.columns:
            unreliable = (
                frame["date_source"].astype("string").str.lower().eq("unreliable")
            )
            logger.info("ненадёжных дат: %s", f"{int(unreliable.sum()):,}")


if __name__ == "__main__":
    main()
