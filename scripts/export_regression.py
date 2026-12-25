import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from models.baseline_regression import (
    SURPRISE_TARGET,
    SplitConfig,
    _all_feature_sets,
    _fit_regression,
    common_model_frame,
    split_frame,
)


def export_models(results: Path, dataset: str) -> str:
    """
    Перенести параметры регрессий и контрольные недели в переносимый JSON.

    Parameters:
        - results: каталог расчёта регрессий;
        - dataset: версия снимка исходных таблиц.

    Returns:
        Параметры, метрики и признаки без текстов новостей.
    """

    run = results / "surprise_regression"
    metadata = json.loads((results / "run_metadata.json").read_text())
    alphas = metadata["surprise_regression_selected_alphas"]
    frame = pd.read_parquet(results / "model_frame.parquet")
    parts = split_frame(
        common_model_frame(frame, SURPRISE_TARGET),
        SplitConfig(**metadata["split"]),
    )
    development = pd.concat([parts["train"], parts["validation"]], ignore_index=True)
    test = parts["test"].copy()
    reference = pd.read_csv(run / "predictions.csv", parse_dates=["release_date"])
    np.testing.assert_array_equal(reference.release_date, test.release_date)
    metrics = pd.read_csv(run / "metrics.csv").set_index("model")
    models = []
    features = _all_feature_sets()
    for name, row in metrics.iterrows():
        if name == "zero":
            continue
        group, method = name.rsplit("_", 1)
        columns = features[group]
        alpha = alphas.get(name)
        estimator = Ridge(alpha=alpha) if method == "ridge" else LinearRegression()
        pipeline = _fit_regression(
            development,
            columns,
            SURPRISE_TARGET,
            estimator,
        )
        scaler = pipeline.named_steps["scaler"]
        weights = estimator.coef_ / scaler.scale_
        bias = float(estimator.intercept_ - weights @ scaler.mean_)
        medians = pipeline.named_steps["imputer"].statistics_
        values = test[list(columns)].to_numpy(dtype=float)
        predicted = np.where(np.isnan(values), medians, values) @ weights + bias
        np.testing.assert_allclose(
            predicted,
            reference[name],
            atol=1e-10,
            rtol=0,
        )
        models.append(
            {
                "id": name,
                "method": method,
                "alpha": alpha,
                "intercept": bias,
                "weights": dict(zip(columns, weights, strict=True)),
                "medians": dict(zip(columns, medians, strict=True)),
                "mae": row.mae,
                "rmse": row.rmse,
                "sign_accuracy": row.sign_accuracy,
            },
        )

    test["release_date"] = test.release_date.dt.strftime("%Y-%m-%d")
    test["forecast_monday"] = test.forecast_monday.dt.strftime("%Y-%m-%d")
    names = ["forecast_monday", "release_date", SURPRISE_TARGET, "article_count"]
    weeks = test[[*names, *features["m1_full"]]].to_json(
        orient="records",
        double_precision=15,
    )
    return json.dumps(
        {
            "dataset": dataset,
            "train_weeks": len(development),
            "models": models,
            "weeks": json.loads(weeks),
        },
        allow_nan=False,
        indent=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("dataset")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(export_models(args.results, args.dataset) + "\n")
