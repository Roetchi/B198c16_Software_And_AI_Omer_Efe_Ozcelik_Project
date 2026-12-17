"""SQLite store for suggestions and human decisions (the audit log).

I designed Risk Runner to only ever *suggest* skipping or quarantining a
test. A named person must approve, and I write every step to the log.
"""
from __future__ import annotations

import json
import sqlite3
import time


class AuditStore:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS suggestions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created REAL NOT NULL,
                kind TEXT NOT NULL,          -- 'skip_tests' or 'quarantine'
                commit_id INTEGER NOT NULL,
                payload TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
            );
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                suggestion_id INTEGER NOT NULL REFERENCES suggestions(id),
                created REAL NOT NULL,
                approver TEXT NOT NULL,
                decision TEXT NOT NULL,      -- 'approved' or 'rejected'
                note TEXT NOT NULL DEFAULT ''
            );
            """
        )

    def suggest(self, kind: str, commit_id: int, payload: dict) -> int:
        cur = self.db.execute(
            "INSERT INTO suggestions (created, kind, commit_id, payload) VALUES (?,?,?,?)",
            (time.time(), kind, commit_id, json.dumps(payload)),
        )
        self.db.commit()
        return int(cur.lastrowid)

    def decide(self, suggestion_id: int, approver: str, decision: str, note: str = "") -> None:
        if decision not in ("approved", "rejected"):
            raise ValueError("decision must be 'approved' or 'rejected'")
        if not approver.strip():
            raise ValueError("a named approver is required")
        row = self.db.execute("SELECT status FROM suggestions WHERE id=?", (suggestion_id,)).fetchone()
        if row is None:
            raise KeyError(f"no suggestion {suggestion_id}")
        if row["status"] != "pending":
            raise ValueError(f"suggestion {suggestion_id} is already {row['status']}")
        self.db.execute(
            "INSERT INTO decisions (suggestion_id, created, approver, decision, note) VALUES (?,?,?,?,?)",
            (suggestion_id, time.time(), approver.strip(), decision, note),
        )
        self.db.execute("UPDATE suggestions SET status=? WHERE id=?", (decision, suggestion_id))
        self.db.commit()

    def status(self, suggestion_id: int) -> str:
        row = self.db.execute("SELECT status FROM suggestions WHERE id=?", (suggestion_id,)).fetchone()
        if row is None:
            raise KeyError(f"no suggestion {suggestion_id}")
        return row["status"]

    def audit(self) -> list[dict]:
        rows = self.db.execute(
            """SELECT s.id, s.kind, s.commit_id, s.status, s.payload,
                      d.approver, d.decision, d.note
               FROM suggestions s LEFT JOIN decisions d ON d.suggestion_id = s.id
               ORDER BY s.id"""
        ).fetchall()
        return [{**dict(r), "payload": json.loads(r["payload"])} for r in rows]
