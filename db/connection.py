"""Modular database connection helpers (SQLite default, SQLAlchemy-ready for MySQL/PostgreSQL)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import config


def resolve_db_path(db_path: Path | str | None = None) -> Path:
    """Return an absolute Path to the SQLite database file."""
    if db_path is None:
        return config.DB_PATH
    path = Path(db_path)
    return path if path.is_absolute() else (config.BASE_DIR / path)


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and dict-like rows."""
    target = resolve_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(target), timeout=30.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON;")
    return con


def get_sqlalchemy_engine(database_url: str | None = None, db_path: Path | str | None = None):
    """
    Create a SQLAlchemy engine for SQLite, MySQL, or PostgreSQL when configured.
    Keeps the persistence layer modular for future server database migration.
    """
    from sqlalchemy import create_engine

    url = (database_url or config.DATABASE_URL).strip()
    if not url:
        target = resolve_db_path(db_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{target.as_posix()}"
    return create_engine(url, future=True)
