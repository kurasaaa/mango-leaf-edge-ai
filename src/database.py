"""SQLite scan history (local, offline)."""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import config

log = logging.getLogger(__name__)


class DatabaseError(RuntimeError):
    pass


SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    source TEXT,
    image_path TEXT,
    segmentation_path TEXT,
    explanation_path TEXT,
    predicted_class TEXT,
    confidence REAL,
    uncertainty INTEGER NOT NULL,          -- 1 = uncertain / rejected
    status TEXT NOT NULL,                  -- diagnosis | uncertain | error
    uncertainty_reason TEXT,
    affected_area_percent REAL,            -- NULL when severity unavailable
    severity TEXT,                         -- NULL when not graded
    severity_available INTEGER NOT NULL DEFAULT 0,
    severity_note TEXT,
    inference_ms REAL,
    total_ms REAL,
    model_version TEXT,
    probabilities TEXT,                    -- JSON
    quality_warnings TEXT,                 -- JSON
    details TEXT                           -- JSON (timings, segmentation, etc.)
);
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id INTEGER REFERENCES scans(id),
    timestamp TEXT NOT NULL,
    notification_type TEXT,
    status TEXT NOT NULL,                  -- sent | suppressed | failed | disabled
    suppression_reason TEXT,
    message TEXT
);
CREATE INDEX IF NOT EXISTS idx_scans_ts ON scans(timestamp);
"""


class Database:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else config.path("database")
        self._lock = threading.Lock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as c:
                c.executescript(SCHEMA)
        except (sqlite3.Error, OSError) as e:
            raise DatabaseError(f"Database unavailable ({self.path}): {e}") from e

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _exec(self, sql, params=(), fetch=None):
        try:
            with self._lock, self._connect() as c:
                cur = c.execute(sql, params)
                if fetch == "one":
                    return cur.fetchone()
                if fetch == "all":
                    return cur.fetchall()
                return cur.lastrowid
        except sqlite3.Error as e:
            log.exception("Database error")
            raise DatabaseError(f"Database error: {e}") from e

    # ------------------------------------------------------------------ scans
    def insert_scan(self, r: dict) -> int:
        cols = ["timestamp", "source", "image_path", "segmentation_path", "explanation_path", "predicted_class",
                "confidence", "uncertainty", "status", "uncertainty_reason", "affected_area_percent", "severity",
                "severity_available", "severity_note", "inference_ms", "total_ms", "model_version",
                "probabilities", "quality_warnings", "details"]
        row = dict(r)
        row.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
        for k in ("probabilities", "quality_warnings", "details"):
            if k in row and not isinstance(row[k], str):
                row[k] = json.dumps(row[k])
        row["uncertainty"] = int(bool(row.get("uncertainty")))
        row["severity_available"] = int(bool(row.get("severity_available")))
        values = [row.get(c) for c in cols]
        return self._exec(f"INSERT INTO scans ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", values)

    def update_scan_paths(self, scan_id: int, **paths) -> None:
        allowed = {"image_path", "segmentation_path", "explanation_path"}
        sets = {k: v for k, v in paths.items() if k in allowed}
        if sets:
            self._exec(f"UPDATE scans SET {', '.join(f'{k}=?' for k in sets)} WHERE id=?", [*sets.values(), scan_id])

    @staticmethod
    def _row(row) -> dict | None:
        if row is None:
            return None
        d = dict(row)
        for k in ("probabilities", "quality_warnings", "details"):
            if d.get(k):
                try:
                    d[k] = json.loads(d[k])
                except json.JSONDecodeError:
                    pass
        d["uncertainty"] = bool(d["uncertainty"])
        d["severity_available"] = bool(d["severity_available"])
        return d

    def get_scan(self, scan_id: int) -> dict | None:
        return self._row(self._exec("SELECT * FROM scans WHERE id=?", (scan_id,), "one"))

    def list_scans(self, limit: int = 50, offset: int = 0) -> list[dict]:
        rows = self._exec("SELECT * FROM scans ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset), "all")
        return [self._row(r) for r in rows]

    def count_scans(self) -> int:
        return self._exec("SELECT COUNT(*) AS n FROM scans", fetch="one")["n"]

    def previous_confident_scan(self, before_id: int) -> dict | None:
        return self._row(self._exec(
            "SELECT * FROM scans WHERE id < ? AND status='diagnosis' ORDER BY id DESC LIMIT 1", (before_id,), "one"))

    def summary(self) -> dict:
        q = lambda sql: self._exec(sql, fetch="all")  # noqa: E731
        total = self.count_scans()
        dist = {r["predicted_class"]: r["n"] for r in q(
            "SELECT predicted_class, COUNT(*) AS n FROM scans WHERE status='diagnosis' GROUP BY predicted_class ORDER BY n DESC")}
        sev = {(r["severity"] or "not graded"): r["n"] for r in q(
            "SELECT severity, COUNT(*) AS n FROM scans WHERE status='diagnosis' GROUP BY severity")}
        agg = self._exec("SELECT AVG(confidence) AS c, AVG(inference_ms) AS t, AVG(affected_area_percent) AS a, "
                         "SUM(uncertainty) AS u, SUM(status='error') AS e FROM scans", fetch="one")
        return {
            "total_scans": total,
            "diagnosed_scans": sum(dist.values()),
            "uncertain_scans": int(agg["u"] or 0),
            "error_scans": int(agg["e"] or 0),
            "disease_distribution": dist,
            "severity_distribution": sev,
            "average_confidence": round(agg["c"], 4) if agg["c"] is not None else None,
            "average_inference_ms": round(agg["t"], 1) if agg["t"] is not None else None,
        }

    # ------------------------------------------------------------------ notifications
    def insert_notification(self, scan_id: int | None, notification_type: str, status: str,
                            suppression_reason: str | None = None, message: str | None = None) -> int:
        return self._exec(
            "INSERT INTO notifications (scan_id, timestamp, notification_type, status, suppression_reason, message) "
            "VALUES (?,?,?,?,?,?)",
            (scan_id, datetime.now().isoformat(timespec="seconds"), notification_type, status, suppression_reason, message))

    def last_sent_notification(self) -> dict | None:
        r = self._exec("SELECT * FROM notifications WHERE status='sent' ORDER BY id DESC LIMIT 1", fetch="one")
        return dict(r) if r else None

    def list_notifications(self, limit: int = 100) -> list[dict]:
        return [dict(r) for r in self._exec("SELECT * FROM notifications ORDER BY id DESC LIMIT ?", (limit,), "all")]
