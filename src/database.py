"""PostgreSQL connection pool and LangGraph PostgresSaver checkpointer lifecycle."""

from __future__ import annotations

import os
import threading
from urllib.parse import urlparse

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from src.llm import logger

_db_lock = threading.Lock()
_pool: ConnectionPool | None = None
_checkpointer: PostgresSaver | None = None
_travel_graph = None


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Please add your PostgreSQL connection URL to .env"
        )

    if "sslmode=" not in database_url:
        parsed = urlparse(database_url)
        host = (parsed.hostname or "").lower()
        is_local = host in {"", "localhost", "127.0.0.1", "::1"}
        sslmode = "prefer" if is_local else "require"
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode={sslmode}"

    return database_url


def init_checkpointer():
    """Initialize the PostgreSQL pool, checkpointer tables, and compiled graph."""
    global _pool, _checkpointer, _travel_graph
    from src.graph import graph

    with _db_lock:
        if _travel_graph is not None:
            return _travel_graph

        database_url = get_database_url()
        pool: ConnectionPool | None = None
        try:
            pool = ConnectionPool(
                conninfo=database_url,
                min_size=1,
                max_size=5,
                timeout=10,
                kwargs={"autocommit": True, "row_factory": dict_row},
                open=True,
            )
            checkpointer = PostgresSaver(pool)
            checkpointer.setup()
            from src.repositories import ensure_domain_tables

            ensure_domain_tables(pool)
            compiled = graph.compile(checkpointer=checkpointer)
        except Exception as exc:
            logger.error("PostgreSQL initialization failed (%s)", type(exc).__name__)
            if pool is not None:
                try:
                    pool.close()
                except Exception:
                    pass
            raise RuntimeError(
                "PostgreSQL initialization failed. Verify DATABASE_URL and that PostgreSQL is running."
            ) from exc

        _pool = pool
        _checkpointer = checkpointer
        _travel_graph = compiled
        return _travel_graph


def close_checkpointer() -> None:
    """Close the PostgreSQL connection pool on shutdown."""
    global _pool, _checkpointer, _travel_graph

    with _db_lock:
        if _pool is not None:
            try:
                _pool.close()
            finally:
                _pool = None
                _checkpointer = None
                _travel_graph = None


def get_travel_graph():
    """Return the compiled LangGraph instance, initializing PostgreSQL lazily if needed."""
    if _travel_graph is not None:
        return _travel_graph
    return init_checkpointer()


def get_pool() -> ConnectionPool | None:
    """Return the active PostgreSQL connection pool if initialized."""
    return _pool


def is_database_ready() -> tuple[bool, str]:
    """Check whether PostgreSQL checkpointer pool is initialized and reachable."""
    if _pool is None:
        return False, "Database pool is not initialized."
    try:
        with _pool.connection(timeout=5) as conn:
            conn.execute("SELECT 1")
        return True, "connected"
    except Exception:
        return False, "Database connection check failed."
