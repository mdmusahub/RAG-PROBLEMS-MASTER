"""
FILE:      database/database.py
PURPOSE:   SQLite engine/session setup for the whole app.
INPUT:     `DATABASE_URL` from config.py (defaults to a local SQLite file).
PROCESSING: Creates a SQLAlchemy engine + sessionmaker; `init_db()` creates
           every table from database/models.py if it doesn't exist yet.
OUTPUT:    `get_session()` context manager used by database/repository.py.
WHO CALLS IT: app.py (calls init_db() once at startup), database/repository.py.
WHAT IT CALLS: database/models.py (Base.metadata).
"""
from __future__ import annotations

from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base

try:
    from config import DATABASE_URL
except ImportError:  # running database/ standalone (e.g. tests without config.py on path)
    DATABASE_URL = "sqlite:///neurolens.db"

# check_same_thread=False is required because Streamlit can call into the
# same session from different internal threads during a rerun.
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Create every table declared in database/models.py if missing."""
    Base.metadata.create_all(bind=engine)


@contextmanager
def get_session():
    """Context-managed session: `with get_session() as db: ...`."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
