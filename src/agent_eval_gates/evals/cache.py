"""A small SQLite key-value cache for agent runs and judge verdicts.

Re-running a dataset after a scorer or rubric tweak shouldn't re-run every
agent call, and re-scoring an unchanged output shouldn't spend another judge
call. Both are keyed by a hash of everything that could change the answer
(``cache_key``), in their own namespace (``run``, ``judge``, ``pairwise``).
Values are JSON; the file is safe to share between processes (WAL mode).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (namespace, key)
);
"""


def _encode(value: Any) -> Any:
    """``json.dumps`` fallback: models by their JSON dump, sets sorted."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    return repr(value)


def cache_key(*parts: Any) -> str:
    """A sha256 hex digest over a stable JSON encoding of ``parts``.

    Keys are sorted and separators fixed, so equal inputs give equal keys
    across processes and Python versions.
    """
    text = json.dumps(
        list(parts),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_encode,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class KVCache:
    """``get``/``set`` JSON values by ``(namespace, key)`` in a SQLite file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        # No fsync per write: a cache may lose its last entries on power loss,
        # and a 10k-case run shouldn't wait on 10k disk syncs.
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.executescript(_SCHEMA)
        self._lock = threading.Lock()

    def get(self, namespace: str, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM kv WHERE namespace = ? AND key = ?",
                (namespace, key),
            ).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, namespace: str, key: str, value: Any) -> None:
        text = json.dumps(value, ensure_ascii=False, default=_encode)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO kv VALUES (?, ?, ?, ?)",
                (namespace, key, text, datetime.now(UTC).isoformat()),
            )

    def count(self, namespace: str | None = None) -> int:
        sql = "SELECT COUNT(*) FROM kv"
        params: tuple[str, ...] = ()
        if namespace is not None:
            sql, params = sql + " WHERE namespace = ?", (namespace,)
        with self._lock:
            return int(self._conn.execute(sql, params).fetchone()[0])

    def clear(self, namespace: str | None = None) -> None:
        sql = "DELETE FROM kv"
        params: tuple[str, ...] = ()
        if namespace is not None:
            sql, params = sql + " WHERE namespace = ?", (namespace,)
        with self._lock, self._conn:
            self._conn.execute(sql, params)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> KVCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
