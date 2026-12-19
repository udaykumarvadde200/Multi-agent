"""PostgreSQL domain persistence tables and optional Redis/in-memory TTL cache."""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

from src.llm import logger

DOMAIN_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trip_records (
    trip_id TEXT PRIMARY KEY,
    user_id TEXT,
    user_query TEXT NOT NULL DEFAULT '',
    constraints_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    budget_summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    validation_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    agent_statuses_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    approved BOOLEAN,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS trip_agent_runs (
    id BIGSERIAL PRIMARY KEY,
    trip_id TEXT NOT NULL REFERENCES trip_records(trip_id) ON DELETE CASCADE,
    agent_name TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS trip_approvals (
    id BIGSERIAL PRIMARY KEY,
    trip_id TEXT NOT NULL REFERENCES trip_records(trip_id) ON DELETE CASCADE,
    action TEXT NOT NULL,
    feedback TEXT NOT NULL DEFAULT '',
    approved BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS trip_sources (
    id BIGSERIAL PRIMARY KEY,
    trip_id TEXT NOT NULL REFERENCES trip_records(trip_id) ON DELETE CASCADE,
    category TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    retrieved_at TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def ensure_domain_tables(pool: Any) -> bool:
    """Create persistent domain audit tables if PostgreSQL pool is available."""
    if pool is None:
        return False
    try:
        with pool.connection(timeout=5) as conn:
            conn.execute(DOMAIN_SCHEMA_SQL)
        return True
    except Exception as exc:
        logger.warning("Domain table initialization skipped (%s)", type(exc).__name__)
        return False


def persist_trip_snapshot(pool: Any, result: dict[str, Any], *, user_id: str | None = None) -> bool:
    """Best-effort upsert of a trip's summary, agent statuses, and source URLs into PostgreSQL."""
    trip_id = str(result.get("thread_id") or "").strip()
    if pool is None or not trip_id:
        return False
    try:
        with pool.connection(timeout=5) as conn:
            conn.execute(
                """
                INSERT INTO trip_records (
                    trip_id, user_id, user_query, constraints_json, budget_summary_json,
                    validation_json, agent_statuses_json, approved, updated_at
                )
                VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s, NOW())
                ON CONFLICT (trip_id) DO UPDATE SET
                    constraints_json = EXCLUDED.constraints_json,
                    budget_summary_json = EXCLUDED.budget_summary_json,
                    validation_json = EXCLUDED.validation_json,
                    agent_statuses_json = EXCLUDED.agent_statuses_json,
                    approved = EXCLUDED.approved,
                    updated_at = NOW();
                """,
                (
                    trip_id,
                    user_id or "",
                    str((result.get("trip_constraints") or {}).get("destination") or ""),
                    json.dumps(result.get("normalized_constraints") or {}),
                    json.dumps(result.get("budget_summary") or {}),
                    json.dumps(result.get("validation_results") or {}),
                    json.dumps(result.get("agent_statuses") or {}),
                    result.get("approved"),
                ),
            )
            statuses = result.get("agent_statuses") or {}
            for name, st in statuses.items():
                conn.execute(
                    "INSERT INTO trip_agent_runs (trip_id, agent_name, status, payload_json) VALUES (%s, %s, %s, '{}'::jsonb)",
                    (trip_id, str(name), str(st)),
                )
            for item in ((result.get("price_research_results") or {}).get("items") or []):
                for src in (item.get("sources") or []):
                    conn.execute(
                        "INSERT INTO trip_sources (trip_id, category, provider, url, retrieved_at) VALUES (%s, %s, %s, %s, %s)",
                        (
                            trip_id,
                            str(item.get("category") or ""),
                            str(src.get("provider") or ""),
                            str(src.get("url") or ""),
                            str(src.get("retrieved_at") or ""),
                        ),
                    )
        return True
    except Exception as exc:
        logger.warning("Trip snapshot persistence skipped (%s)", type(exc).__name__)
        return False


def persist_approval_record(
    pool: Any,
    trip_id: str,
    *,
    action: str,
    feedback: str = "",
    approved: bool = False,
) -> bool:
    if pool is None or not trip_id:
        return False
    try:
        with pool.connection(timeout=5) as conn:
            conn.execute(
                "INSERT INTO trip_approvals (trip_id, action, feedback, approved) VALUES (%s, %s, %s, %s)",
                (trip_id, action, feedback or "", bool(approved)),
            )
        return True
    except Exception as exc:
        logger.warning("Approval audit persistence skipped (%s)", type(exc).__name__)
        return False


class TTLCache:
    """Thread-safe TTL cache using Redis when REDIS_URL is configured, else bounded in-memory dict."""

    def __init__(self, default_ttl_seconds: int = 300, max_items: int = 512):
        self.default_ttl = default_ttl_seconds
        self.max_items = max_items
        self._lock = threading.Lock()
        self._mem: dict[str, tuple[float, str]] = {}
        self._redis = None
        redis_url = os.getenv("REDIS_URL", "").strip()
        if redis_url:
            try:
                import redis  # type: ignore

                client = redis.from_url(redis_url, socket_timeout=2, decode_responses=True)
                client.ping()
                self._redis = client
                logger.info("Redis cache connected.")
            except Exception as exc:
                logger.warning("Redis unavailable (%s); falling back to in-memory TTL cache.", type(exc).__name__)

    def get(self, key: str) -> Any | None:
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                return None
        with self._lock:
            entry = self._mem.get(key)
            if not entry:
                return None
            expires_at, raw = entry
            if time.monotonic() > expires_at:
                self._mem.pop(key, None)
                return None
            return json.loads(raw)

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        ttl = int(ttl_seconds or self.default_ttl)
        raw = json.dumps(value)
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl, raw)
                return
            except Exception:
                pass
        with self._lock:
            if len(self._mem) >= self.max_items:
                oldest_key = min(self._mem, key=lambda k: self._mem[k][0])
                self._mem.pop(oldest_key, None)
            self._mem[key] = (time.monotonic() + ttl, raw)


travel_cache = TTLCache()
