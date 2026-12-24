"""Database tables. SQLite locally, Postgres when DATABASE_URL is set."""
from __future__ import annotations

import os

from sqlalchemy import (
    Column, DateTime, ForeignKey, Integer, MetaData, String, Table, UniqueConstraint, create_engine, event, func,
)

metadata = MetaData()

users = Table(
    "users", metadata,
    Column("id", Integer, primary_key=True),
    Column("username", String(24), nullable=False),
    Column("username_key", String(24), nullable=False, unique=True),  # lower-cased, so "Sam" and "sam" clash
    Column("password_hash", String(72), nullable=False),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
)

sessions = Table(
    "sessions", metadata,
    Column("token_hash", String(64), primary_key=True),  # SHA-256; the token itself is never stored
    Column("user_id", ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("expires_at", Integer, nullable=False),  # unix seconds
)

picks = Table(
    "picks", metadata,
    Column("id", Integer, primary_key=True),
    Column("user_id", ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("match_id", String(80), nullable=False),
    Column("pick", Integer, nullable=False),        # 0 home, 1 draw, 2 away
    Column("correct", Integer, nullable=False),     # 0 or 1
    Column("model_correct", Integer, nullable=False),
    UniqueConstraint("user_id", "match_id"),
)


def make_engine(url: str | None = None):
    url = url or os.environ.get("DATABASE_URL") or "sqlite:///local.db"
    # Hosts hand out postgres:// URLs; SQLAlchemy needs the driver named.
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            url = "postgresql+psycopg://" + url[len(prefix):]
    # pool_pre_ping: free Postgres sleeps when idle and drops its connections.
    engine = create_engine(url, pool_pre_ping=True)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(connection, _record):
            connection.execute("PRAGMA foreign_keys=ON")
    return engine
