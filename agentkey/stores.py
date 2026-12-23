"""Where call records live. The store is the arbiter of "has this run already"."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

# Record states
IN_PROGRESS = "in_progress"
SUCCEEDED = "succeeded"
FAILED = "failed"          # definite failure: safe to retry
AMBIGUOUS = "ambiguous"    # unknown outcome: not safe to retry blindly


@dataclass
class Record:
    key: str
    args_hash: str
    state: str
    result: object = None
    error: str | None = None
    attempts: int = 1
    updated_at: float = 0.0


class Store(ABC):
    """Atomic record storage keyed by decision key."""

    @abstractmethod
    def claim(self, key: str, args_hash: str, now: float) -> tuple[bool, Record]:
        """Atomically create an IN_PROGRESS record if none exists.

        Returns ``(True, record)`` if this caller claimed the key, or
        ``(False, existing)`` if a record already exists.
        """

    @abstractmethod
    def reclaim(self, key: str, expected_state: str, now: float) -> bool:
        """Atomically move a FAILED (or stale IN_PROGRESS) record back to
        IN_PROGRESS for a retry. Returns False if someone else got there first."""

    @abstractmethod
    def finish(self, key: str, state: str, result: object = None, error: str | None = None,
               now: float | None = None) -> None:
        """Record the outcome of an attempt."""

    @abstractmethod
    def get(self, key: str) -> Record | None: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...


class MemoryStore(Store):
    """Thread-safe in-process store. Fine for tests and single-process agents."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, Record] = {}

    def claim(self, key, args_hash, now):
        with self._lock:
            existing = self._records.get(key)
            if existing is not None:
                return False, _copy(existing)
            rec = Record(key, args_hash, IN_PROGRESS, updated_at=now)
            self._records[key] = rec
            return True, _copy(rec)

    def reclaim(self, key, expected_state, now):
        with self._lock:
            rec = self._records.get(key)
            if rec is None or rec.state != expected_state:
                return False
            rec.state = IN_PROGRESS
            rec.error = None
            rec.attempts += 1
            rec.updated_at = now
            return True

    def finish(self, key, state, result=None, error=None, now=None):
        with self._lock:
            rec = self._records[key]
            rec.state, rec.result, rec.error = state, result, error
            rec.updated_at = time.time() if now is None else now

    def get(self, key):
        with self._lock:
            rec = self._records.get(key)
            return _copy(rec) if rec else None

    def delete(self, key):
        with self._lock:
            self._records.pop(key, None)


def _copy(rec: Record) -> Record:
    return Record(**rec.__dict__)


class SQLiteStore(Store):
    """Durable store. Survives process restarts, so a replayed turn after a
    crash still sees what already ran. Results must be JSON-serializable.

    The PRIMARY KEY on ``key`` is the backstop: if two workers race, the
    database lets exactly one INSERT win.
    """

    def __init__(self, path: str = "agentkey.db") -> None:
        self._path = path
        self._local = threading.local()
        with self._conn() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS calls (
                    key TEXT PRIMARY KEY,
                    args_hash TEXT NOT NULL,
                    state TEXT NOT NULL,
                    result TEXT,
                    error TEXT,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                )"""
            )

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self._path, timeout=30, isolation_level=None)
            conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn = conn
        return conn

    def claim(self, key, args_hash, now):
        conn = self._conn()
        try:
            conn.execute(
                "INSERT INTO calls (key, args_hash, state, updated_at) VALUES (?, ?, ?, ?)",
                (key, args_hash, IN_PROGRESS, now),
            )
            return True, Record(key, args_hash, IN_PROGRESS, updated_at=now)
        except sqlite3.IntegrityError:
            return False, self.get(key)

    def reclaim(self, key, expected_state, now):
        cur = self._conn().execute(
            "UPDATE calls SET state = ?, error = NULL, attempts = attempts + 1, updated_at = ? "
            "WHERE key = ? AND state = ?",
            (IN_PROGRESS, now, key, expected_state),
        )
        return cur.rowcount == 1

    def finish(self, key, state, result=None, error=None, now=None):
        self._conn().execute(
            "UPDATE calls SET state = ?, result = ?, error = ?, updated_at = ? WHERE key = ?",
            (state, json.dumps(result), error, time.time() if now is None else now, key),
        )

    def get(self, key):
        row = self._conn().execute(
            "SELECT key, args_hash, state, result, error, attempts, updated_at FROM calls WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return Record(row[0], row[1], row[2],
                      json.loads(row[3]) if row[3] is not None else None,
                      row[4], row[5], row[6])

    def delete(self, key):
        self._conn().execute("DELETE FROM calls WHERE key = ?", (key,))
