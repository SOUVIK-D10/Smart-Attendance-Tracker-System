from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import Config, PROJECT_ROOT, config as default_config


class Base(DeclarativeBase):
    pass


def _prepare_engine_url(db_url: str, base_dir: Path = PROJECT_ROOT) -> str:
    if db_url.startswith("sqlite:///"):
        raw_path = db_url.removeprefix("sqlite:///")
        path = Path(raw_path)
        resolved = path if path.is_absolute() else (base_dir / path).resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{resolved.as_posix()}"
    return db_url


def create_db_engine(cfg: Config = default_config) -> Engine:
    url = _prepare_engine_url(cfg.db_url)
    connect_args: dict[str, object] = {}

    if url.startswith("sqlite:"):
        connect_args["check_same_thread"] = False

    engine = create_engine(
        url,
        echo=cfg.app_debug,
        future=True,
        connect_args=connect_args,
    )

    if url.startswith("sqlite:"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

    return engine


engine: Engine = create_db_engine()

SessionLocal: sessionmaker[Session] = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
    class_=Session,
)


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    Base.metadata.create_all(bind=engine)