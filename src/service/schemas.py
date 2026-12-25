from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

type Method = Literal["ols", "ridge"]
type Metric = Literal["mae", "rmse", "sign_accuracy"]


class Info(BaseModel):
    """Задача исследования и границы проверки."""

    description: str
    dataset: str
    train_weeks: int
    test_weeks: int
    first_release: date
    last_release: date


class Health(BaseModel):
    """Готовность базы и моделей."""

    status: Literal["ok"] = "ok"


class Error(BaseModel):
    """Описание ошибки запроса."""

    detail: str


class Credentials(BaseModel):
    """Учётные данные администратора для получения JWT."""

    username: str
    password: SecretStr


class Token(BaseModel):
    """Токен для заголовка Authorization."""

    access_token: str
    token_type: Literal["bearer"] = Field(default="bearer")
    expires_in: int


class Scores(BaseModel):
    """Ошибки в млн баррелей и доля совпавших знаков от 0 до 1."""

    mae: float
    rmse: float
    sign_accuracy: float


class Coefficients(Scores):
    """Регрессия с учтённой стандартизацией и медианами обучающей выборки."""

    id: str
    method: Method
    alpha: float | None
    intercept: float
    weights: dict[str, float]
    medians: dict[str, float]


class Week(BaseModel):
    """Исторические значения на момент прогноза и опубликованный сюрприз."""

    forecast_monday: date
    release_date: date
    surprise_mmbbl: float
    article_count: int
    log_article_count: float
    scored_share: float
    direction_mean: float
    actual_lag1: float | None
    surprise_lag1: float | None
    actual_lag2: float | None
    surprise_lag2: float | None
    actual_lag3: float | None
    surprise_lag3: float | None
    actual_lag4: float | None
    surprise_lag4: float | None


class Snapshot(BaseModel):
    """Выгрузка понедельничных регрессий."""

    dataset: str
    train_weeks: int
    models: list[Coefficients]
    weeks: list[Week]


class Experiment(Scores):
    """Параметры и итоговые метрики одного эксперимента."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    method: Method
    alpha: float | None
    features: list[str]
    dataset: str
    status: Literal["completed"]
    train_weeks: int
    test_weeks: int


class Point(BaseModel):
    """Прогноз и факт отклонения от консенсуса в млн баррелей."""

    forecast_monday: date
    release_date: date
    prediction: float
    surprise_mmbbl: float
    article_count: int
    scored_share: float
    direction_mean: float


class Results(BaseModel):
    """Метрики и прогнозы по неделям тестового периода."""

    experiment: Experiment
    points: list[Point]


class Scenario(BaseModel):
    """Без замены признаков используется архивная неделя релиза EIA."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-z0-9_]+$",
        examples=["m1_full_ols"],
    )
    release_date: date = Field(examples=["2025-01-02"])
    article_count: int | None = Field(
        default=None,
        ge=1,
        le=10_000_000,
        description="Число статей в семидневном окне M1",
    )
    scored_share: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Доля оценённых заголовков M1",
    )
    direction_mean: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        description="Средняя направленность заголовков M1 full",
    )


class Forecast(Scenario):
    """Сохранённый расчёт сценария в млн баррелей."""

    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime
    prediction: float
    surprise_mmbbl: float


class Page[T](BaseModel):
    """Страница записей и число результатов до ограничения выдачи."""

    total: int
    items: list[T]
