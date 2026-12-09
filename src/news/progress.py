from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from news.mediacloud import downloaded_months, month_windows
from news.regions import Region
from news.settings import NewsSettings


def rows(path: Path) -> int | None:
    """
    Число строк parquet-файла по метаданным, без чтения данных.

    Parameters:
        - path: файл.

    Returns:
        Число строк; None, если файла нет.
    """

    return pq.ParquetFile(path).metadata.num_rows if path.exists() else None


def up_to_date(output: Path, inputs: list[Path]) -> bool:
    """Выход существует и не старше каждого входного файла."""
    if not output.exists():
        return False
    stamp = output.stat().st_mtime_ns
    return all(path.exists() and path.stat().st_mtime_ns <= stamp for path in inputs)


def attempted_candidates(settings: NewsSettings, texts: list[Path]) -> int | None:
    """Уникальные текущие кандидаты с попыткой загрузки, включая ошибки."""
    if not texts:
        return None
    attempted = set()
    for path in texts:
        attempted.update(pd.read_parquet(path, columns=["story_id"])["story_id"])
    if settings.candidates_path.exists():
        candidates = pd.read_parquet(settings.candidates_path, columns=["story_id"])
        attempted.intersection_update(candidates["story_id"])
    return len(attempted)


def finished(
    settings: NewsSettings,
    index: list[Path],
    filtered: list[Path],
    texts: list[Path],
    candidates: int | None,
    attempted: int | None,
) -> bool:
    """Весь период обработан, каждый кандидат опробован, сборка актуальна."""
    if candidates is None or candidates != (attempted or 0):
        return False
    expected = {
        f"{start:%Y-%m}"
        for start, _ in month_windows(settings.start_date, settings.end_date)
    }
    if not expected.issubset(downloaded_months(settings.index_dir)):
        return False
    if not {path.name for path in index}.issubset(path.name for path in filtered):
        return False
    stages = [
        *((settings.filtered_dir / path.name, [path]) for path in index),
        (settings.stories_path, index),
        (settings.candidates_path, [settings.stories_path, *filtered]),
    ]
    # При нуле кандидатов сборщику нечего читать: part-файлов ещё нет.
    if candidates or settings.dataset_path.exists():
        stages.append((settings.dataset_path, [settings.candidates_path, *texts]))
    return all(up_to_date(output, inputs) for output, inputs in stages)


def region_status(settings: NewsSettings, name: str) -> dict:
    """
    Состояние прогона одного региона по файлам на диске.

    Parameters:
        - settings: пути региона;
        - name: имя региона.

    Returns:
        Строка таблицы `status`.
    """

    total = len(month_windows(settings.start_date, settings.end_date))
    index = sorted(settings.index_dir.glob("stories_*.parquet"))
    filtered = sorted(settings.filtered_dir.glob("stories_*.parquet"))
    texts = sorted(settings.fulltext_dir.glob("part-*.parquet"))
    singles = [settings.stories_path, settings.candidates_path, settings.dataset_path]
    files = [*index, *filtered, *texts, *(path for path in singles if path.exists())]
    updated = max((path.stat().st_mtime for path in files), default=None)
    # Локальное время машины: его сравнивают с часами на той же машине
    stamp = datetime.fromtimestamp(updated) if updated else None  # noqa: DTZ006
    candidates = rows(settings.candidates_path)
    attempted = attempted_candidates(settings, texts)
    state = "processing" if files else "not_started"
    if finished(settings, index, filtered, texts, candidates, attempted):
        state = "finished"
    return {
        "region": name,
        "months": f"{len(downloaded_months(settings.index_dir))}/{total}",
        "index": rows(settings.stories_path),
        "filtered": f"{len(filtered)}/{len(index)}" if index else None,
        "candidates": candidates,
        "texts": attempted,
        "dataset": 0
        if state == "finished" and candidates == 0
        else rows(settings.dataset_path),
        "updated": f"{stamp:%Y-%m-%d %H:%M}" if stamp else None,
        "state": state,
    }


def status(base: NewsSettings, regions: list[Region]) -> pd.DataFrame:
    """
    Таблица прогона по регионам: что скачано, отфильтровано и собрано.

    Parameters:
        - base: общие настройки;
        - regions: регионы по порядку.

    Returns:
        Строка на регион; пустая ячейка - этап ещё не начат.
    """

    # object: иначе колонки с пропусками станут float и 7921 выведется как 7921.0
    table = pd.DataFrame(
        [region_status(region.settings(base), region.name) for region in regions],
        dtype=object,
    )
    return table.fillna("")


def format_status(table: pd.DataFrame) -> str:
    """Три группы стран по алфавиту, с колонками только для своего этапа."""
    sections = []
    for state, title, columns in (
        ("finished", "Already finished countries", ["region", "dataset"]),
        ("processing", "Processing", ["region", "candidates", "texts", "dataset"]),
        ("not_started", "Not started", ["region"]),
    ):
        group = table.loc[table["state"] == state, columns].sort_values("region")
        for column in columns[1:]:
            group[column] = group[column].map(
                lambda value: f"{value:,}" if value != "" else "—",
            )
        group = group.rename(columns={"region": "country"})
        text = group.to_string(index=False) if not group.empty else "(none)"
        sections.append(f"{title} ({len(group)})\n{text}")
    sections.append(
        "texts = unique candidates attempted, including failed pages; "
        "dataset = articles in the saved dataset."
    )
    return "\n\n".join(sections)
