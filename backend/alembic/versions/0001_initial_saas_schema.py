"""Initial multi-user SaaS schema (idempotent for legacy SQLite DBs).

Revision ID: 0001_initial_saas_schema
Revises:
Create Date: 2026-12-29
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

from app.core.database import Base

revision: str = "0001_initial_saas_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _ensure_column(conn, table_name: str, col_name: str, col_type: str) -> None:
    existing = {c["name"] for c in inspect(conn).get_columns(table_name)}
    if col_name not in existing:
        conn.execute(sa.text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type}"))


def upgrade() -> None:
    bind = op.get_bind()
    # Create all missing tables in dependency order
    Base.metadata.create_all(bind=bind)

    # Upgrade legacy SQLite tables that pre-date owner_id
    tables = set(inspect(bind).get_table_names())
    if "datasets" in tables:
        _ensure_column(bind, "datasets", "owner_id", "INTEGER")
    if "experiments" in tables:
        _ensure_column(bind, "experiments", "owner_id", "INTEGER")
        _ensure_column(bind, "experiments", "model_selection_json", "TEXT")
        _ensure_column(bind, "experiments", "progress_json", "TEXT")
    if "training_runs" in tables:
        _ensure_column(bind, "training_runs", "owner_id", "INTEGER")
        _ensure_column(bind, "training_runs", "optimization_json", "TEXT")
    if "predictions" in tables:
        _ensure_column(bind, "predictions", "owner_id", "INTEGER")


def downgrade() -> None:
    bind = op.get_bind()
    for tbl in (
        "usage_records",
        "chat_messages",
        "chat_conversations",
        "reports",
        "training_jobs",
        "models",
        "login_attempts",
        "auth_tokens",
        "sessions",
        "users",
    ):
        if tbl in set(inspect(bind).get_table_names()):
            op.drop_table(tbl)
