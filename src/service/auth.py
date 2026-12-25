from datetime import UTC, datetime, timedelta
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings

from .schemas import Credentials, Token


class Settings(BaseSettings):
    """Доступ к операциям администратора."""

    admin_user: str = Field(default="admin", min_length=1)
    admin_password: SecretStr = Field(min_length=16)
    jwt_secret: SecretStr = Field(min_length=32)


def issue_token(credentials: Credentials, settings: Settings) -> Token:
    """Проверить учётные данные и выдать JWT на 30 минут."""

    password = credentials.password.get_secret_value().encode()
    expected = settings.admin_password.get_secret_value().encode()
    if (
        not compare_digest(password, expected)
        or credentials.username != settings.admin_user
    ):
        raise HTTPException(401, "Неверное имя или пароль")
    now = datetime.now(UTC)
    lifetime = timedelta(minutes=30)
    encoded = jwt.encode(
        {"sub": settings.admin_user, "iat": now, "exp": now + lifetime},
        settings.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
    return Token(access_token=encoded, expires_in=int(lifetime.total_seconds()))


async def require_admin(
    request: Request,
    bearer: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(HTTPBearer(auto_error=False, bearerFormat="JWT")),
    ],
) -> None:
    """Разрешить удаление только владельцу действующего токена администратора."""

    settings: Settings = request.app.state.settings
    challenge = {"WWW-Authenticate": "Bearer"}
    if bearer is None:
        raise HTTPException(
            401,
            "Нужен токен администратора",
            headers=challenge,
        )
    try:
        claims = jwt.decode(
            bearer.credentials,
            settings.jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            options={"require": ["sub", "exp", "iat"]},
        )
    except jwt.InvalidTokenError as error:
        raise HTTPException(
            401,
            "Токен недействителен или истёк",
            headers=challenge,
        ) from error
    if claims["sub"] != settings.admin_user:
        raise HTTPException(403, "Недостаточно прав")
