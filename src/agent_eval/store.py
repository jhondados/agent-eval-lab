"""SQLite storage for runs and their traces."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from agent_eval.runner import Run, Trial

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    agent TEXT NOT NULL,
    header TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trials (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    task_id TEXT NOT NULL,
    trial INTEGER NOT NULL,
    category TEXT,
    body TEXT NOT NULL,
    PRIMARY KEY (run_id, task_id, trial)
);
"""


class RunNotFound(KeyError):
    pass


class Store:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.environ.get("AGENT_EVAL_DB", "runs/agent-eval.db"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    def save(self, run: Run) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?)",
                (run.id, run.created_at, run.agent, run.model_dump_json(exclude={"trials"})),
            )
            db.executemany(
                "INSERT INTO trials VALUES (?, ?, ?, ?, ?)",
                [(run.id, t.task_id, t.trial, t.category, t.model_dump_json()) for t in run.trials],
            )

    def list_ids(self) -> list[str]:
        with self._connect() as db:
            return [row[0] for row in db.execute("SELECT id FROM runs ORDER BY created_at DESC, id DESC")]

    def load(self, run_id: str) -> Run:
        with self._connect() as db:
            header = db.execute("SELECT header FROM runs WHERE id = ?", (run_id,)).fetchone()
            if header is None:
                raise RunNotFound(run_id)
            rows = db.execute("SELECT body FROM trials WHERE run_id = ? ORDER BY rowid", (run_id,)).fetchall()
        run = Run.model_validate_json(header[0][:-1] + ',"trials":[]}')
        run.trials = [Trial.model_validate_json(body) for (body,) in rows]
        return run
