from math import fsum, log1p

from .database import Model
from .schemas import Point, Scenario, Week


def predict(
    model: Model,
    week: Week,
    scenario: Scenario | None = None,
) -> float:
    """
    Рассчитать отклонение от консенсуса по обученной линейной модели.

    Parameters:
        - model: коэффициенты в исходном масштабе;
        - week: признаки на понедельник;
        - scenario: замены новостных признаков.

    Returns:
        Прогноз в млн баррелей.

    Raises:
        ValueError: замена не входит в набор признаков регрессии.
    """

    values = week.model_dump()
    if scenario is not None:
        changes = scenario.model_dump(
            exclude={"model", "release_date"},
            exclude_none=True,
        )
        if "article_count" in changes:
            changes["log_article_count"] = log1p(changes.pop("article_count"))
        if changes.keys() - model.weights.keys():
            msg = "Выбранная модель не использует указанные новостные признаки"
            raise ValueError(msg)
        values.update(changes)
    return model.intercept + fsum(
        weight * (model.medians[key] if values[key] is None else values[key])
        for key, weight in model.weights.items()
    )


def backtest(model: Model, weeks: list[Week]) -> list[Point]:
    """Рассчитать архивные прогнозы без записи в историю сценариев."""

    return [
        Point(
            forecast_monday=week.forecast_monday,
            release_date=week.release_date,
            prediction=predict(model, week),
            surprise_mmbbl=week.surprise_mmbbl,
            article_count=week.article_count,
            scored_share=week.scored_share,
            direction_mean=week.direction_mean,
        )
        for week in weeks
    ]
