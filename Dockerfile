FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv export --locked --only-group service --output-file requirements.txt > /dev/null \
    && uv pip install --require-hashes --prefix /install -r requirements.txt

FROM python:3.12-slim
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY --from=build /install /usr/local
COPY alembic.ini .
COPY migrations migrations
COPY src/service src/service
USER 10001:10001
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn service.app:app --host 0.0.0.0 --port 8000"]
