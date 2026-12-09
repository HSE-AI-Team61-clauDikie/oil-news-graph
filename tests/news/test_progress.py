import os
from pathlib import Path

import pandas as pd
import pytest

from news import progress
from news.progress import status
from news.regions import Region
from news.settings import NewsSettings


def make_region(name: str) -> Region:
    """
    Регион с одной коллекцией.

    Parameters:
        - name: имя региона.

    Returns:
        Регион для тестов.
    """

    return Region(
        name=name,
        countries=["US"],
        collection_ids=[1],
        languages=["en"],
        terms=["oil"],
    )


def test_status_counts_stages_from_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = make_region("us").settings(NewsSettings(_env_file=None))
    frame = pd.DataFrame({"story_id": ["a", "b", "c"]})
    for path in (
        settings.index_dir / "stories_2026-09_2026-10.parquet",
        settings.stories_path,
        settings.filtered_dir / "stories_2026-09_2026-10.parquet",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
    frame.head(2).to_parquet(settings.candidates_path)

    table = status(NewsSettings(_env_file=None), [make_region("us"), make_region("sa")])

    us, sa = table.to_dict("records")
    assert us["months"] == "2/142"
    assert us["index"] == 3
    assert us["filtered"] == "1/1"
    assert us["candidates"] == 2
    assert us["texts"] == ""
    assert us["updated"] != ""
    assert us["state"] == "processing"
    assert sa == {
        "region": "sa",
        "months": "0/142",
        "index": "",
        "filtered": "",
        "candidates": "",
        "texts": "",
        "dataset": "",
        "updated": "",
        "state": "not_started",
    }


def save_region(name: str, *, empty: bool = False) -> NewsSettings:
    """Сохранить полный индекс, оценки и свежий датасет тестового региона."""
    settings = make_region(name).settings(NewsSettings(_env_file=None))
    frame = pd.DataFrame({"story_id": ["a", "b"]})
    for path in (
        settings.index_dir / "stories_2015-01_2026-10.parquet",
        settings.stories_path,
        settings.filtered_dir / "stories_2015-01_2026-10.parquet",
        settings.candidates_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        (frame.head(0) if empty else frame).to_parquet(path)
    if not empty:
        settings.fulltext_dir.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(settings.fulltext_dir / "part-00000.parquet")
        settings.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        # Одна попытка не дала текста: это всё равно завершённый проход.
        frame.head(1).to_parquet(settings.dataset_path)
    return settings


def test_finished_allows_failed_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    save_region("qa")

    result = progress.region_status(
        make_region("qa").settings(NewsSettings(_env_file=None)), "qa"
    )

    assert result["state"] == "finished"
    assert result["texts"] == 2
    assert result["dataset"] == 1


def test_retries_and_unrelated_ids_do_not_finish_missing_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = save_region("us")
    pd.DataFrame({"story_id": ["a", "a", "unrelated"]}).to_parquet(
        settings.fulltext_dir / "part-00000.parquet",
    )
    # Даже свежая сборка не компенсирует отсутствие попытки кандидата b.
    pd.DataFrame({"story_id": ["a"]}).to_parquet(settings.dataset_path)

    result = progress.region_status(settings, "us")

    assert result["state"] == "processing"
    assert result["texts"] == 1


@pytest.mark.parametrize("stage", ["index", "filtered", "candidates", "texts"])
def test_stale_stage_is_still_processing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = save_region("qa")
    paths = {
        "index": settings.index_dir / "stories_2015-01_2026-10.parquet",
        "filtered": settings.filtered_dir / "stories_2015-01_2026-10.parquet",
        "candidates": settings.candidates_path,
        "texts": settings.fulltext_dir / "part-00000.parquet",
    }
    newer = settings.dataset_path.stat().st_mtime_ns + 1_000_000_000
    os.utime(paths[stage], ns=(newer, newer))

    assert progress.region_status(settings, "qa")["state"] == "processing"


@pytest.mark.parametrize("missing", ["stories_path", "candidates_path", "dataset_path"])
def test_missing_stage_is_still_processing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = save_region("qa")
    getattr(settings, missing).unlink()

    assert progress.region_status(settings, "qa")["state"] == "processing"


def test_incomplete_index_is_not_finished(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = save_region("qa")
    for directory in [settings.index_dir, settings.filtered_dir]:
        (directory / "stories_2015-01_2026-10.parquet").rename(
            directory / "stories_2026-10.parquet"
        )

    assert progress.region_status(settings, "qa")["state"] == "processing"


def test_equal_score_file_count_does_not_hide_an_unfiltered_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = save_region("qa")
    (settings.filtered_dir / "stories_2015-01_2026-10.parquet").rename(
        settings.filtered_dir / "stories_2026-10.parquet",
    )

    assert progress.region_status(settings, "qa")["state"] == "processing"


def test_scores_older_than_index_are_not_finished(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = save_region("qa")
    index = settings.index_dir / "stories_2015-01_2026-10.parquet"
    scored = settings.filtered_dir / index.name
    old = index.stat().st_mtime_ns - 1_000_000_000
    os.utime(scored, ns=(old, old))

    assert progress.region_status(settings, "qa")["state"] == "processing"


def test_zero_candidates_can_finish_without_text_parts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = save_region("qa", empty=True)

    result = progress.region_status(settings, "qa")

    assert result["state"] == "finished"
    assert result["dataset"] == 0


def test_grouped_status_has_requested_columns_and_alphabetical_order() -> None:
    frame = pd.DataFrame(
        [
            {
                "region": "us",
                "state": "processing",
                "candidates": 2000,
                "texts": 1000,
                "dataset": 500,
            },
            {
                "region": "qa",
                "state": "finished",
                "candidates": 20,
                "texts": 20,
                "dataset": 10,
            },
            {
                "region": "sa",
                "state": "not_started",
                "candidates": "",
                "texts": "",
                "dataset": "",
            },
            {
                "region": "at",
                "state": "finished",
                "candidates": 30,
                "texts": 30,
                "dataset": 25,
            },
        ]
    )

    output = progress.format_status(frame)

    done, rest = output.split("Processing (1)")
    running, waiting = rest.split("Not started (1)")
    assert "Already finished countries (2)" in done
    assert "candidates" not in done
    assert done.index("at") < done.index("qa")
    assert "candidates" in running
    assert "texts" in running
    assert "dataset" in running
    assert "2,000" in running
    assert "1,000" in running
    assert "sa" in waiting


def test_empty_status_groups_are_explicit() -> None:
    frame = pd.DataFrame(columns=["region", "state", "candidates", "texts", "dataset"])

    output = progress.format_status(frame)

    assert output.count("(none)") == 3
