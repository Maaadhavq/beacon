"""Engine, session, and schema creation.

Same shape as the sensor-data-pipeline database module, with one addition: the
SQLite branch has to create the parent directory, because the default warehouse
lives under `data/` which is gitignored and therefore absent on a fresh clone.

Azure SQL uses `mssql+pymssql`. That choice is about build simplicity rather
than driver preference -- pyodbc needs the msodbcsql18 apt stanza in the image
and a driver install on Windows, while pymssql ships wheels with a statically
linked FreeTDS that already speaks TLS. docs/DECISIONS.md carries the swap if it
ever needs reversing.
"""

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from beacon.config import settings

Base = declarative_base()


def _connect_args(url: str) -> dict:
    if url.startswith("sqlite"):
        # FastAPI serves each request on a different thread.
        return {"check_same_thread": False}
    return {}


def _ensure_sqlite_directory(url: str) -> None:
    prefix = "sqlite:///"
    if url.startswith(prefix) and not url.startswith(prefix + ":memory:"):
        Path(url[len(prefix):]).parent.mkdir(parents=True, exist_ok=True)


_ensure_sqlite_directory(settings.DATABASE_URL)

engine = create_engine(
    settings.DATABASE_URL,
    echo=settings.SQL_ECHO,
    connect_args=_connect_args(settings.DATABASE_URL),
    pool_pre_ping=True,  # Azure SQL serverless drops idle connections when it auto-pauses
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db(bind=None) -> None:
    """Create any missing tables. Safe to call repeatedly."""
    from beacon.warehouse import models  # noqa: F401  -- registers the mappings

    Base.metadata.create_all(bind=bind or engine)
