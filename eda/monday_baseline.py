"""Score the news archive and evaluate a Monday U.S. crude-stock forecast."""

import argparse
import re
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from inventory_direction import score_headlines
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DERIVED = Path(__file__).resolve().parent / "data/derived"
ARCHIVE_START = pd.Timestamp("2015-01-01")
ARCHIVE_END = pd.Timestamp("2026-10-31")
WEEK = pd.Timedelta(weeks=1)
HISTORY = [
    f"{metric}_lag{lag}" for lag in (1, 2, 3, 4) for metric in ("actual", "surprise")
]
TARGET = "surprise_mmbbl"
WORD = re.compile(r"(?u)\b\w\w+\b")


def week_monday(days: pd.Series) -> pd.Series:
    return days.dt.normalize() - pd.to_timedelta(days.dt.day_of_week, unit="D")


def score_archive(articles: pd.DataFrame) -> pd.DataFrame:
    """Keep every row and record the reason a row cannot contribute to the signal."""
    articles = articles.copy()
    articles["publication_day"] = articles[["date", "publish_date"]].max(axis=1)
    articles["forecast_monday"] = week_monday(articles.publication_day) + WEEK
    quality = articles.loc[articles.quality_ok].sort_values(
        ["publication_day", "story_id", "region"]
    )
    articles["status"] = "quality_excluded"
    articles.loc[quality.index, "status"] = "duplicate"
    originals = quality.drop_duplicates("text_hash", keep="first")
    articles.loc[originals.index, "status"] = "inventory_reporting"
    usable = originals.loc[~originals.topic_inventory_reporting]
    scores = score_headlines(usable)
    articles["direction"] = scores.reindex(articles.index)
    articles.loc[usable.index, "status"] = "unsupported_language"
    articles.loc[scores.index[scores.notna()], "status"] = "scored"
    return articles


def monday_news(articles: pd.DataFrame) -> pd.DataFrame:
    usable = articles.loc[articles.status.isin(["scored", "unsupported_language"])]
    return usable.groupby("forecast_monday").agg(
        article_count=("direction", "size"),
        scored_count=("direction", "count"),
        direction_mean=("direction", "mean"),
        first_news_day=("publication_day", "min"),
        last_news_day=("publication_day", "max"),
    )


def monday_releases(releases: pd.DataFrame) -> pd.DataFrame:
    """Use lagged reporting weeks whose outcomes were public by Sunday."""
    releases = releases.sort_values(["release_date", "period"]).reset_index(drop=True)
    releases = releases.assign(forecast_monday=week_monday(releases.period) + WEEK)
    releases["forecast_at"] = (
        releases.forecast_monday + pd.Timedelta(hours=9)
    ).dt.tz_localize("America/New_York")
    history = releases.set_index("period")
    if not history.index.is_unique:
        msg = "The target calendar must have one first-release label per reporting week"
        raise ValueError(msg)
    for lag in (1, 2, 3, 4):
        previous = releases.period - lag * WEEK
        public = previous.map(history.release_date).lt(releases.forecast_monday)
        releases[f"actual_lag{lag}"] = previous.map(history.actual_mmbbl).where(public)
        releases[f"surprise_lag{lag}"] = previous.map(history[TARGET]).where(public)
    return releases


def evaluation_frame(releases: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
    weekly = monday_releases(releases).join(monday_news(articles), on="forecast_monday")
    monday = weekly.forecast_monday
    weekly["complete_news_window"] = (monday - WEEK).ge(ARCHIVE_START) & (
        monday - pd.Timedelta(days=1)
    ).le(ARCHIVE_END)
    for name in ("article_count", "scored_count"):
        weekly[name] = (
            weekly[name].fillna(0).astype(int).where(weekly.complete_news_window)
        )
    weekly["direction_mean"] = weekly.direction_mean.where(weekly.complete_news_window)
    weekly["log_article_count"] = np.log1p(weekly.article_count)
    return weekly


def weekly_headlines(articles: pd.DataFrame) -> pd.Series:
    usable = articles.loc[articles.status.isin(["scored", "unsupported_language"])]
    return usable.groupby("forecast_monday").title.agg("\n".join)


def stable_hash(word: str) -> int:
    return crc32(word.encode("utf-8"))


def train_word2vec(documents: pd.Series) -> Word2Vec:
    with TemporaryDirectory() as directory:
        corpus = Path(directory) / "headlines.txt"
        with corpus.open("w", encoding="utf-8") as file:
            for document in documents:
                for headline in document.splitlines():
                    file.write(" ".join(WORD.findall(headline.casefold())) + "\n")
        return Word2Vec(
            corpus_file=str(corpus),
            vector_size=48,
            min_count=10,
            epochs=3,
            workers=1,
            seed=6107,
            hashfxn=stable_hash,
        )


def mean_word_vectors(model: Word2Vec, documents: pd.Series) -> np.ndarray:
    vectors = []
    for document in documents:
        counts = Counter(WORD.findall(document.casefold()))
        words = [word for word in counts if word in model.wv]
        if not words:
            vectors.append(np.zeros(model.vector_size))
            continue
        vectors.append(
            model.wv.get_mean_vector(
                words, weights=[counts[word] for word in words], pre_normalize=False
            )
        )
    return np.vstack(vectors)


def predict_numeric_baseline(
    train: pd.DataFrame,
    held_out: pd.DataFrame,
    columns: list[str],
) -> np.ndarray:
    """
    Обучить Ridge с медианным заполнением и стандартизацией.

    Parameters:
        - train: обучающие недели с таргетом;
        - held_out: недели для прогноза;
        - columns: используемые признаки.

    Returns:
        Прогнозы в порядке строк held_out.
    """

    baseline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=10),
    )
    baseline.fit(train[columns], train[TARGET].to_numpy(dtype=float))
    return baseline.predict(held_out[columns])


def predict_baselines(
    train: pd.DataFrame, held_out: pd.DataFrame, documents: pd.Series
) -> dict[str, np.ndarray]:
    y = train[TARGET].to_numpy(dtype=float)
    counts = [*HISTORY, "log_article_count"]
    features = [*counts, "direction_mean"]
    predictions = {"zero_surprise": np.zeros(len(held_out))}
    for name, columns in (
        ("M0_history", HISTORY),
        ("M1_count", counts),
        ("M1_direction", features),
    ):
        predictions[name] = predict_numeric_baseline(
            train,
            held_out,
            columns,
        )

    train_docs = train.forecast_monday.map(documents).fillna("")
    test_docs = held_out.forecast_monday.map(documents).fillna("")
    matrix = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    train_numeric = matrix.fit_transform(train[features])
    test_numeric = matrix.transform(held_out[features])
    texts = TfidfVectorizer(min_df=3, max_features=20_000, sublinear_tf=True)
    train_all = hstack([train_numeric, texts.fit_transform(train_docs)], format="csr")
    test_all = hstack([test_numeric, texts.transform(test_docs)], format="csr")
    predictions["M2_tfidf"] = (
        Ridge(alpha=10, solver="lsqr").fit(train_all, y).predict(test_all)
    )

    word2vec = train_word2vec(
        train.forecast_monday.drop_duplicates().map(documents).fillna("")
    )
    train_all = np.column_stack(
        [train_numeric, mean_word_vectors(word2vec, train_docs)]
    )
    test_all = np.column_stack([test_numeric, mean_word_vectors(word2vec, test_docs)])
    predictions["M2_word2vec"] = Ridge(alpha=10).fit(train_all, y).predict(test_all)
    return predictions


def evaluate_models(
    weekly: pd.DataFrame,
    predict: Callable[[pd.DataFrame, pd.DataFrame], dict[str, np.ndarray]],
    split: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Оценить модели на общем временном разбиении.

    Parameters:
        - weekly: недели с датами релизов, таргетом и признаками;
        - predict: модели, обучаемые на первом из двух переданных наборов;
        - split: validation для 2022 года или test для 2023–2026 годов.

    Returns:
        Метрики и прогнозы по неделям.

    Raises:
        ValueError: для разбиения нет обучающих или оцениваемых недель.
    """

    start, stop = {"validation": ("2022", "2023"), "test": ("2023", "2027")}[split]
    weeks = weekly.loc[
        weekly.complete_news_window
        & weekly[TARGET].notna()
        & weekly.release_date.ge(weekly.forecast_monday)
    ]
    held_out = weeks.loc[weeks.forecast_monday.between(start, stop, inclusive="left")]
    train = weeks.loc[weeks.release_date.lt(held_out.forecast_monday.min())]
    if train.empty or held_out.empty:
        msg = f"Для разбиения {split} нужны обучающие и оцениваемые недели"
        raise ValueError(msg)

    y = held_out[TARGET].to_numpy(dtype=float)
    forecasts = held_out[["release_date", "period", "forecast_at", TARGET]].assign(
        split=split
    )
    scores = []
    for name, predictions in predict(train, held_out).items():
        forecasts[name] = predictions
        scores.append(
            {
                "split": split,
                "model": name,
                "train_weeks": len(train),
                "weeks": len(held_out),
                "mae_mmbbl": np.abs(y - predictions).mean(),
                "rmse_mmbbl": np.sqrt(np.square(y - predictions).mean()),
                "sign_accuracy": (np.sign(y) == np.sign(predictions)).mean(),
            }
        )
    return pd.DataFrame(scores), forecasts


def evaluate(
    weekly: pd.DataFrame, documents: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Вернуть метрики и прогнозы бейзлайнов на валидации и тесте."""

    predict = partial(predict_baselines, documents=documents)
    validation_metrics, validation_forecasts = evaluate_models(
        weekly,
        predict,
        "validation",
    )
    test_metrics, test_forecasts = evaluate_models(
        weekly,
        predict,
        "test",
    )
    return (
        pd.concat([validation_metrics, test_metrics], ignore_index=True),
        pd.concat([validation_forecasts, test_forecasts], ignore_index=True),
    )


def run(output: Path) -> pd.DataFrame:
    articles = pd.read_parquet(
        DERIVED / "news/articles.parquet",
        columns=[
            "region",
            "story_id",
            "date",
            "publish_date",
            "language",
            "url",
            "title",
            "text_hash",
            "quality_ok",
            "topic_inventory_reporting",
        ],
    )
    scored = score_archive(articles)
    releases = pd.read_parquet(
        DERIVED / "weekly_frame.parquet",
        columns=["release_date", "period", "actual_mmbbl", TARGET],
    )
    weekly = evaluation_frame(releases, scored)
    metrics, predictions = evaluate(weekly, weekly_headlines(scored))

    output.mkdir(parents=True, exist_ok=True)
    scored.drop(columns=["quality_ok", "topic_inventory_reporting"]).to_parquet(
        output / "article_scores.parquet", index=False
    )
    weekly.to_parquet(output / "weekly_features.parquet", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    scored.groupby(["language", "status", "direction"], dropna=False).size().rename(
        "articles"
    ).to_csv(output / "language_coverage.csv")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DERIVED / "monday_baseline")
    args = parser.parse_args()
    print(run(args.output).round(4).to_string(index=False))  # noqa: T201 - CLI summary


if __name__ == "__main__":
    main()
