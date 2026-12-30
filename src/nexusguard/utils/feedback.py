"""Lightweight SQLite store for human-in-the-loop analyst feedback.

Records AML investigator dispositions (`confirmed_illicit`, `false_positive`,
`escalated`) so feedback can be audited and fed into future retraining cycles.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

__all__ = ["FeedbackStore", "VALID_DISPOSITIONS"]

VALID_DISPOSITIONS = {"confirmed_illicit", "false_positive", "escalated"}


class FeedbackStore:
    """SQLite-backed store for analyst alert dispositions."""

    def __init__(self, db_path: str | Path = "data/analyst_feedback.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    node_id INTEGER NOT NULL,
                    disposition TEXT NOT NULL,
                    analyst_note TEXT DEFAULT '',
                    model_prob REAL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record(
        self,
        node_id: int,
        disposition: str,
        analyst_note: str = "",
        model_prob: float | None = None,
    ) -> Dict[str, Any]:
        """Insert a new analyst disposition record."""
        if disposition not in VALID_DISPOSITIONS:
            raise ValueError(
                f"Invalid disposition '{disposition}'. Must be one of: {sorted(VALID_DISPOSITIONS)}"
            )

        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback (node_id, disposition, analyst_note, model_prob, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (int(node_id), disposition, analyst_note, model_prob, created_at),
            )
            conn.commit()
            row_id = cur.lastrowid

        return {
            "id": row_id,
            "node_id": int(node_id),
            "disposition": disposition,
            "analyst_note": analyst_note,
            "model_prob": model_prob,
            "created_at": created_at,
        }

    def list_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recent feedback records."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, node_id, disposition, analyst_note, model_prob, created_at "
                "FROM feedback ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def summary(self) -> Dict[str, int]:
        """Return counts per disposition type."""
        counts = {k: 0 for k in sorted(VALID_DISPOSITIONS)}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT disposition, COUNT(*) AS cnt FROM feedback GROUP BY disposition"
            ).fetchall()
        for r in rows:
            counts[r["disposition"]] = int(r["cnt"])
        counts["total"] = sum(counts.values())
        return counts
