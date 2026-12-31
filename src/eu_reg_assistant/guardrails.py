"""Operational guardrails backed by one unified SQLite store (:memory: or persistent WAL file)."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


class _SQLiteStore:
    """Thread-safe persistent SQLite connection (:memory: or WAL file set up once)."""

    def __init__(self, db_path: Path | str | None) -> None:
        self._lock = threading.Lock()
        if db_path is None:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        else:
            path = Path(db_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(
                str(path), timeout=5.0, check_same_thread=False, isolation_level=None
            )
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class SlidingWindowRateLimiter:
    """Per-client and global sliding-window rate limiter (in-memory or SQLite WAL)."""

    def __init__(
        self,
        *,
        max_requests: int = 20,
        window_seconds: int = 60,
        global_multiplier: int = 5,
        db_path: Path | str | None = None,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.global_max = max_requests * global_multiplier
        self._store = _SQLiteStore(db_path)
        with self._store.transaction() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS rate_limit_events "
                "(ts REAL NOT NULL, client_key TEXT NOT NULL)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rl_ts ON rate_limit_events(ts)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rl_client_ts ON rate_limit_events(client_key, ts)"
            )

    def close(self) -> None:
        self._store.close()

    def allow(self, client_key: str, *, now: float | None = None) -> bool:
        """Return True and record the request if within limits; False if rate-limited."""
        ts = time.time() if now is None else now
        cutoff = ts - self.window_seconds
        with self._store.transaction() as conn:
            conn.execute("DELETE FROM rate_limit_events WHERE ts <= ?", (cutoff,))
            if int(conn.execute("SELECT COUNT(*) FROM rate_limit_events").fetchone()[0]) >= (
                self.global_max
            ):
                return False
            client_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM rate_limit_events WHERE client_key = ?",
                    (client_key,),
                ).fetchone()[0]
            )
            if client_cnt >= self.max_requests:
                return False
            conn.execute(
                "INSERT INTO rate_limit_events(ts, client_key) VALUES (?, ?)",
                (ts, client_key),
            )
            return True


class DailySpendTracker:
    """UTC daily spend tracker enforcing an atomic hard USD cap on paid providers."""

    def __init__(
        self,
        *,
        max_daily_usd: float = 0.0,
        db_path: Path | str | None = None,
    ) -> None:
        self.max_daily_usd = max(0.0, max_daily_usd)
        self._store = _SQLiteStore(db_path)
        with self._store.transaction() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS daily_spend "
                "(day TEXT PRIMARY KEY, spent_usd REAL NOT NULL)"
            )

    def close(self) -> None:
        self._store.close()

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(UTC).strftime("%Y-%m-%d")

    def _read_day(self, conn: sqlite3.Connection, day: str) -> float:
        row = conn.execute("SELECT spent_usd FROM daily_spend WHERE day = ?", (day,)).fetchone()
        return float(row[0]) if row else 0.0

    def reserve(self, *, provider_name: str, max_cost_usd: float) -> tuple[str, float] | None:
        """Atomically reserve worst-case request cost before calling a paid LLM.

        Returns (utc_day, reserved_usd) — with 0.0 for local free providers — or None if over cap.
        """
        day = self._today_utc()
        if provider_name in ("ollama", "stub"):
            return (day, 0.0)
        if self.max_daily_usd <= 0.0:
            return None
        amount = min(max(0.0, max_cost_usd), self.max_daily_usd)
        with self._store.transaction() as conn:
            current = self._read_day(conn, day)
            if current + amount > self.max_daily_usd + 1e-9:
                return None
            conn.execute(
                "INSERT INTO daily_spend(day, spent_usd) VALUES (?, ?) "
                "ON CONFLICT(day) DO UPDATE SET spent_usd = spent_usd + excluded.spent_usd",
                (day, amount),
            )
            return (day, amount)

    def reconcile(self, *, day: str, reserved_usd: float, actual_usd: float) -> float:
        """Adjust a prior reservation on its exact UTC day to the actual billed USD cost."""
        delta = max(0.0, actual_usd) - max(0.0, reserved_usd)
        with self._store.transaction() as conn:
            current = self._read_day(conn, day)
            updated = max(0.0, current + delta)
            conn.execute(
                "INSERT INTO daily_spend(day, spent_usd) VALUES (?, ?) "
                "ON CONFLICT(day) DO UPDATE SET spent_usd = ?",
                (day, updated, updated),
            )
            return round(updated, 6)

    @property
    def spent_today_usd(self) -> float:
        with self._store.transaction() as conn:
            return round(self._read_day(conn, self._today_utc()), 6)
