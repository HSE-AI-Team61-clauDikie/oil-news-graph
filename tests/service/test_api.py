from collections.abc import Iterator
from math import sqrt
from pathlib import Path
from secrets import token_hex

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from service.app import app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Применить миграцию к отдельной базе каждого теста."""

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path}/oil.db")
    monkeypatch.setenv("ADMIN_USER", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", token_hex(24))
    monkeypatch.setenv("JWT_SECRET", token_hex(32))
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    command.upgrade(config, "head")
    with TestClient(app) as test_client:
        yield test_client
    command.downgrade(config, "base")


def test_ready(client: TestClient) -> None:
    """Проверить метаданные эксперимента и описание защиты."""

    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/info")
    assert info.status_code == 200
    assert info.json()["test_weeks"] == 96
    assert info.json()["train_weeks"] == 518
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert paths["/history/{prediction_id}"]["delete"]["security"]


def test_comparison(client: TestClient) -> None:
    """Сверить сортировку и пересчитать метрики по архивным точкам."""

    page = client.get("/experiments?method=ridge&limit=1&offset=1").json()
    assert page["total"] == 3
    assert len(page["items"]) == 1
    assert page["items"][0]["method"] == "ridge"
    assert client.get("/experiments?limit=0").status_code == 422
    assert client.get("/experiments/missing/metrics").status_code == 404
    assert client.get("/models/compare?metric=mae").json()[0]["id"] == "m1_full_ols"
    models = client.get("/models/compare").json()
    assert len(models) == 6
    assert models[0]["id"] == "m1_counts_ols"
    assert models[0]["sign_accuracy"] == pytest.approx(0.5625)
    for model in models:
        results = client.get(f"/experiments/{model['id']}/metrics").json()
        points = results["points"]
        assert len(points) == 96
        errors = [abs(p["prediction"] - p["surprise_mmbbl"]) for p in points]
        assert sum(errors) / 96 == pytest.approx(model["mae"])
        assert sqrt(sum(e**2 for e in errors) / 96) == pytest.approx(model["rmse"])
    assert client.get("/history").json()["total"] == 0


def test_validation(client: TestClient) -> None:
    """Отклонить неверные границы и признаки чужой модели."""

    body = {"release_date": "2025-01-02", "model": "m0_ols"}
    assert client.post("/forward", json={**body, "scored_share": 2}).status_code == 422
    assert client.post("/forward", json={**body, "article_count": 1}).status_code == 400
    assert client.post("/forward", json={**body, "model": "absent"}).status_code == 404
    assert client.get("/history").json()["total"] == 0


def test_forecast_history_and_auth(client: TestClient) -> None:
    """Сверить прогноз и удалить только выбранный сценарий с валидным JWT."""

    body = {"release_date": "2025-01-02", "model": "m1_counts_ols"}
    response = client.post("/forward", json=body)
    assert response.status_code == 201
    record = response.json()
    assert record["prediction"] == pytest.approx(0.3542647799348586)
    changed = client.post("/forward", json={**body, "article_count": 500})
    assert changed.json()["prediction"] != record["prediction"]
    assert client.get("/history?model=m0_ols").json()["total"] == 0
    history = client.get("/history?model=m1_counts_ols&limit=1&offset=1")
    assert history.json()["items"] == [record]
    url = f"/history/{record['id']}"
    assert client.delete(url).status_code == 401
    invalid = {"Authorization": "Bearer invalid"}
    assert client.delete(url, headers=invalid).status_code == 401
    credentials = {"username": "admin", "password": token_hex(20)}
    assert client.post("/token", json=credentials).status_code == 401
    credentials["password"] = app.state.settings.admin_password.get_secret_value()
    token = client.post("/token", json=credentials).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert client.delete("/history/2147483648", headers=headers).status_code == 422
    assert client.delete(url, headers=headers).status_code == 204
    assert client.delete(url, headers=headers).status_code == 404
    assert client.get("/history").json()["items"] == [changed.json()]
