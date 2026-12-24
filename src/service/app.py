from asyncio import to_thread
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi import Path as ApiPath
from fastapi.staticfiles import StaticFiles
from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from .auth import Settings, issue_token, require_admin
from .database import Model, Prediction, Session, database_url
from .regression import backtest, predict
from .schemas import (
    Credentials,
    Error,
    Experiment,
    Forecast,
    Health,
    Info,
    Method,
    Metric,
    Page,
    Results,
    Scenario,
    Snapshot,
    Token,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Загрузить снимок и синхронизировать результаты при старте приложения."""

    app.state.settings = Settings()
    path = Path(__file__).with_name("regression.json")
    snapshot = Snapshot.model_validate_json(await to_thread(path.read_bytes))
    app.state.snapshot = snapshot
    engine = create_async_engine(database_url(), pool_pre_ping=True)
    app.state.engine = engine
    try:
        async with AsyncSession(engine) as session, session.begin():
            for regression in snapshot.models:
                await session.merge(
                    Model(
                        **regression.model_dump(),
                        dataset=snapshot.dataset,
                        status="completed",
                        train_weeks=snapshot.train_weeks,
                        test_weeks=len(snapshot.weeks),
                        features=list(regression.weights),
                    ),
                )
        yield
    finally:
        await engine.dispose()


app = FastAPI(
    title="Oil News Graph",
    description=(
        "Прогноз отклонения недельного изменения запасов нефти США от консенсуса. "
        "Для удаления расчёта получите JWT через POST /token и укажите его в Authorize."
    ),
    lifespan=lifespan,
    redoc_url=None,
)


async def get_snapshot(request: Request) -> Snapshot:
    """Вернуть проверенные данные текущей версии."""

    return request.app.state.snapshot


Data = Annotated[Snapshot, Depends(get_snapshot)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, le=2_147_483_647)]


@app.get("/info")
async def info(data: Data) -> Info:
    """Показать задачу исследования, версию данных и период проверки."""

    return Info(
        description=(
            "Сравнение OLS и Ridge по истории запасов EIA и новостям. "
            "Цель — разница между первой публикацией изменения запасов "
            "нефти в США и консенсусом в млн баррелей."
        ),
        dataset=data.dataset,
        train_weeks=data.train_weeks,
        test_weeks=len(data.weeks),
        first_release=data.weeks[0].release_date,
        last_release=data.weeks[-1].release_date,
    )


@app.get("/health", responses={503: {"model": Error}})
async def health(session: Session, data: Data) -> Health:
    """Проверить наличие обученных моделей в БД."""

    ids = [model.id for model in data.models]
    try:
        count = await session.scalar(
            select(func.count(Model.id)).where(Model.id.in_(ids)),
        )
    except (SQLAlchemyError, OSError) as error:
        raise HTTPException(503, "База данных недоступна") from error
    if not ids or count != len(ids):
        raise HTTPException(503, "Модели недоступны")
    return Health()


@app.post("/token", responses={401: {"model": Error}})
async def token(credentials: Credentials, request: Request) -> Token:
    """Выдать администратору JWT для удаления записей из истории."""

    return issue_token(credentials, request.app.state.settings)


@app.get("/experiments")
async def experiments(
    session: Session,
    method: Method | None = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> Page[Experiment]:
    """Посмотреть параметры и метрики экспериментов с фильтром по методу."""

    query = select(Model)
    if method:
        query = query.where(Model.method == method)
    count = await session.scalar(select(func.count()).select_from(query.subquery()))
    rows = await session.scalars(query.order_by(Model.id).offset(offset).limit(limit))
    return Page[Experiment](
        total=count or 0,
        items=[Experiment.model_validate(row) for row in rows],
    )


@app.get("/experiments/{id}/metrics", responses={404: {"model": Error}})
async def metrics(
    experiment_id: Annotated[str, ApiPath(alias="id")],
    session: Session,
    data: Data,
) -> Results:
    """Вернуть метрики и прогнозы по неделям вне обучающего периода."""

    model = await session.get(Model, experiment_id)
    if model is None:
        raise HTTPException(404, "Эксперимент не найден")
    return Results(
        experiment=Experiment.model_validate(model),
        points=backtest(model, data.weeks),
    )


@app.get("/models/compare")
async def compare(
    session: Session,
    metric: Metric = "sign_accuracy",
) -> list[Experiment]:
    """Ранжировать модели по точности знака или минимальной ошибке."""

    order = {
        "sign_accuracy": Model.sign_accuracy.desc(),
        "mae": Model.mae.asc(),
        "rmse": Model.rmse.asc(),
    }
    rows = await session.scalars(
        select(Model).order_by(
            order[metric],
            Model.mae,
            Model.id,
        ),
    )
    return [Experiment.model_validate(row) for row in rows]


@app.post(
    "/forward",
    status_code=201,
    responses={400: {"model": Error}, 404: {"model": Error}},
)
async def forward(
    scenario: Scenario,
    session: Session,
    data: Data,
) -> Forecast:
    """Применить регрессию к выбранной неделе и сохранить расчёт в истории."""

    model = await session.get(Model, scenario.model)
    if model is None:
        raise HTTPException(404, "Модель не найдена")
    week = next(
        (w for w in data.weeks if w.release_date == scenario.release_date),
        None,
    )
    if week is None:
        raise HTTPException(404, "В тестовой выборке нет такого релиза EIA")
    try:
        value = predict(
            model,
            week,
            scenario,
        )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    record = Prediction(
        **scenario.model_dump(),
        prediction=value,
        surprise_mmbbl=week.surprise_mmbbl,
    )
    session.add(record)
    await session.commit()
    return Forecast.model_validate(record)


@app.get("/history")
async def history(
    session: Session,
    model: Annotated[str | None, Query(pattern=r"^[a-z0-9_]+$", max_length=64)] = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> Page[Forecast]:
    """Просмотреть сохранённые сценарии от новых к старым."""

    query = select(Prediction)
    if model is not None:
        query = query.where(Prediction.model == model)
    count = await session.scalar(select(func.count()).select_from(query.subquery()))
    rows = await session.scalars(
        query.order_by(Prediction.id.desc()).offset(offset).limit(limit),
    )
    return Page[Forecast](
        total=count or 0,
        items=[Forecast.model_validate(row) for row in rows],
    )


@app.delete(
    "/history/{prediction_id}",
    status_code=204,
    dependencies=[Depends(require_admin)],
    responses={code: {"model": Error} for code in (401, 403, 404)},
)
async def delete_prediction(
    prediction_id: Annotated[int, ApiPath(ge=1, le=2_147_483_647)],
    session: Session,
) -> Response:
    """Удалить одну запись из истории по JWT администратора."""

    statement = delete(Prediction).where(Prediction.id == prediction_id)
    if await session.scalar(statement.returning(Prediction.id)) is None:
        raise HTTPException(404, "Расчёт не найден")
    await session.commit()
    return Response(status_code=204)


app.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True))
