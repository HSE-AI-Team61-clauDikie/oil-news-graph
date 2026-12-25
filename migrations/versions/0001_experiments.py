from typing import Final

import sqlalchemy as sa
from alembic import op

revision: Final = "0001"
down_revision: Final = None


def upgrade() -> None:
    """Создать таблицы результатов обучения и истории прогнозов."""

    op.create_table(
        "experiments",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("method", sa.String(), nullable=False),
        sa.Column("alpha", sa.Float()),
        sa.Column("features", sa.JSON(), nullable=False),
        sa.Column("dataset", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("train_weeks", sa.Integer(), nullable=False),
        sa.Column("test_weeks", sa.Integer(), nullable=False),
        sa.Column("intercept", sa.Float(), nullable=False),
        sa.Column("weights", sa.JSON(), nullable=False),
        sa.Column("medians", sa.JSON(), nullable=False),
        sa.Column("mae", sa.Float(), nullable=False),
        sa.Column("rmse", sa.Float(), nullable=False),
        sa.Column("sign_accuracy", sa.Float(), nullable=False),
    )
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("release_date", sa.Date(), nullable=False),
        sa.Column("article_count", sa.Integer()),
        sa.Column("scored_share", sa.Float()),
        sa.Column("direction_mean", sa.Float()),
        sa.Column("prediction", sa.Float(), nullable=False),
        sa.Column("surprise_mmbbl", sa.Float(), nullable=False),
    )


def downgrade() -> None:
    """Удалить схему прогнозов и экспериментов."""

    op.drop_table("predictions")
    op.drop_table("experiments")
