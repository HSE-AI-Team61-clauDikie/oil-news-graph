from collections.abc import AsyncIterator
from datetime import date, datetime
from os import environ
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import JSON, URL, DateTime, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def database_url() -> URL | str:
    """Собрать адрес PostgreSQL с паролем из окружения."""

    if url := environ.get("DATABASE_URL"):
        return url
    return URL.create(
        "postgresql+asyncpg",
        username="oil",
        password=environ["POSTGRES_PASSWORD"],
        host="db",
        database="oil",
    )


class Base(DeclarativeBase):
    """Метаданные таблиц сервиса."""


class Model(Base):
    """Результат обучения на недельной выборке."""

    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(primary_key=True)
    method: Mapped[str]
    alpha: Mapped[float | None]
    features: Mapped[list[str]] = mapped_column(JSON)
    dataset: Mapped[str]
    status: Mapped[str]
    train_weeks: Mapped[int]
    test_weeks: Mapped[int]
    intercept: Mapped[float]
    weights: Mapped[dict[str, float]] = mapped_column(JSON)
    medians: Mapped[dict[str, float]] = mapped_column(JSON)
    mae: Mapped[float]
    rmse: Mapped[float]
    sign_accuracy: Mapped[float]


class Prediction(Base):
    """Прогноз и замены исходных признаков в сценарии."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    model: Mapped[str]
    release_date: Mapped[date]
    article_count: Mapped[int | None]
    scored_share: Mapped[float | None]
    direction_mean: Mapped[float | None]
    prediction: Mapped[float]
    surprise_mmbbl: Mapped[float]


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Выдать отдельную сессию на запрос."""

    async with AsyncSession(
        request.app.state.engine,
        expire_on_commit=False,
    ) as session:
        yield session


Session = Annotated[AsyncSession, Depends(get_session)]
