"""Database engine, session management, and safe backup-before-migration."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from beyond_the_canopy.config import get_settings
from beyond_the_canopy.db.models import Base, SchemaMigration
from beyond_the_canopy.logging_config import get_logger

logger = get_logger("db")

CURRENT_SCHEMA_VERSION = "2026_01_initial_v1"

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def _sqlite_path_from_url(url: str) -> Path | None:
    if url.startswith("sqlite:///"):
        raw = url[len("sqlite:///") :]
        if raw and raw != ":memory:":
            return Path(raw)
    return None


def _backup_sqlite_before_migration(db_path: Path, backup_dir: Path) -> Path | None:
    if not db_path.exists() or db_path.stat().st_size == 0:
        return None
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = backup_dir / f"pre_migration_{stamp}_{db_path.name}"
    shutil.copy2(db_path, target)
    logger.info("Created pre-migration database backup at %s", target)
    return target


def init_db(database_url: str | None = None) -> Engine:
    global _engine, _SessionLocal
    settings = get_settings()
    url = database_url or settings.database_url

    db_path = _sqlite_path_from_url(url)
    if db_path is not None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        _backup_sqlite_before_migration(db_path, settings.backup_dir)

    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, future=True)

    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_conn, _connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    with session_factory() as session:
        existing = session.get(SchemaMigration, CURRENT_SCHEMA_VERSION)
        if existing is None:
            session.add(
                SchemaMigration(
                    version=CURRENT_SCHEMA_VERSION,
                    description="Initial normalized 24-table biodiversity intelligence schema",
                )
            )
            session.commit()

    _engine = engine
    _SessionLocal = session_factory
    return engine


def get_engine() -> Engine:
    if _engine is None:
        return init_db()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    if _SessionLocal is None:
        init_db()
    assert _SessionLocal is not None
    return _SessionLocal


@contextmanager
def session_scope() -> Iterator[Session]:
    factory = get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a DB session."""
    factory = get_session_factory()
    session = factory()
    try:
        yield session
    finally:
        session.close()
