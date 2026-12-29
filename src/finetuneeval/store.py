"""RunStore: every run, metric and per-prompt score in one local SQLite file.

A new connection per call, so the dashboard's threads never share one.
"""

from __future__ import annotations

import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .config import EvalConfig
from .data import MetricResult, RunStatus, SampleScore
from .errors import FineTuneEvalError, RunInProgressError, RunNotFoundError

SCHEMA_VERSION = 5
# (version that added it, table, column)
MIGRATIONS = [(2, "sample_scores", "base_answer"), (2, "sample_scores", "ft_answer"), (3, "metrics", "note"),
              (4, "sample_scores", "prompt"), (5, "sample_scores", "expected")]
SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    project_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_name       TEXT NOT NULL UNIQUE,
    created_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id      INTEGER NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    status          TEXT NOT NULL CHECK (status IN ('RUNNING', 'SUCCEEDED', 'FAILED')),
    base_model      TEXT NOT NULL,
    finetuned_model TEXT NOT NULL,
    dataset         TEXT,
    config_json     TEXT NOT NULL,
    ftc_verdict     TEXT,
    error           TEXT,
    created_at      TEXT NOT NULL,
    finished_at     TEXT
);
CREATE INDEX IF NOT EXISTS runs_by_project ON runs(project_id);
CREATE TABLE IF NOT EXISTS metrics (
    metric_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    name             TEXT NOT NULL,
    source           TEXT NOT NULL CHECK (source IN ('ftcheck', 'custom')),
    base_value       REAL,
    ft_value         REAL,
    delta            REAL,
    ci_low           REAL,
    ci_high          REAL,
    unit             TEXT NOT NULL,
    verdict          TEXT NOT NULL,
    higher_is_better INTEGER,
    note             TEXT NOT NULL DEFAULT '',
    UNIQUE (run_id, source, name)
);
CREATE TABLE IF NOT EXISTS sample_scores (
    run_id          INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    metric          TEXT NOT NULL,
    probe_id        TEXT NOT NULL,
    base_score      REAL,
    ft_score        REAL,
    base_answer     TEXT NOT NULL DEFAULT '',
    ft_answer       TEXT NOT NULL DEFAULT '',
    prompt          TEXT NOT NULL DEFAULT '',
    expected        TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, metric, probe_id)
) WITHOUT ROWID;
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _num(x: float | None) -> float | None:
    """NaN means "does not count"; in SQL that is NULL."""
    return None if x is None or math.isnan(x) else float(x)


class RunStore:
    def __init__(self, db_path: str | Path = "finetuneeval.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise FineTuneEvalError(f"{self.db_path} was made by a newer version of FineTuneEval")
            if version > 0:       # an existing database: add what it is missing
                for since, table, column in MIGRATIONS:
                    if version < since:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        db = self._connect()
        try:
            db.executescript(SCHEMA)
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        finally:
            db.close()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")   # off by default in SQLite; needed for cascades
        return db

    @contextmanager
    def _db(self):
        """One transaction: commit at the end, roll back on any error."""
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    @staticmethod
    def _status(db: sqlite3.Connection, run_id: int) -> RunStatus:
        row = db.execute("SELECT status FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(f"run {run_id} does not exist")
        return RunStatus(row["status"])

    # ---------------------------------------------------------------- writing

    def create_run(self, config: EvalConfig) -> int:
        dataset = ", ".join(p.name for p in config.probes) or None
        finetuned = config.finetuned_model + (f" + {config.adapter}" if config.adapter else "")
        with self._db() as db:
            db.execute("INSERT INTO projects (repo_name, created_at) VALUES (?, ?) "
                       "ON CONFLICT (repo_name) DO NOTHING", (config.repo, _now()))
            project = db.execute("SELECT project_id FROM projects WHERE repo_name = ?",
                                 (config.repo,)).fetchone()["project_id"]
            return db.execute(
                "INSERT INTO runs (project_id, status, base_model, finetuned_model, dataset, config_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (project, RunStatus.RUNNING.value, config.base_model, finetuned, dataset,
                 config.to_json(), _now())).lastrowid

    def save_metrics(self, run_id: int, results: list[MetricResult],
                     samples: list[SampleScore] = ()) -> None:
        """All of `results` and their per-prompt scores, or nothing."""
        with self._db() as db:
            self._status(db, run_id)
            db.executemany(
                "INSERT INTO metrics (run_id, name, source, base_value, ft_value, delta, ci_low, ci_high, "
                "unit, verdict, higher_is_better, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(run_id, r.name, r.source, _num(r.base_value), _num(r.ft_value), _num(r.delta),
                  _num(r.ci_low), _num(r.ci_high), r.unit, r.verdict, r.higher_is_better, r.note) for r in results])
            db.executemany("INSERT INTO sample_scores (run_id, metric, probe_id, base_score, ft_score, "
                           "base_answer, ft_answer, prompt, expected) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           [(run_id, s.metric, s.probe_id, _num(s.base_score), _num(s.ft_score),
                             s.base_answer, s.ft_answer, s.prompt, s.expected)
                            for s in samples])

    def set_status(self, run_id: int, status: RunStatus, error: str | None = None,
                   ftc_verdict: str | None = None) -> None:
        finished = None if status is RunStatus.RUNNING else _now()
        with self._db() as db:
            self._status(db, run_id)
            db.execute("UPDATE runs SET status = ?, finished_at = ?, error = ?, "
                       "ftc_verdict = COALESCE(?, ftc_verdict) WHERE run_id = ?",
                       (status.value, finished, error, ftc_verdict, run_id))

    def delete_run(self, run_id: int, force: bool = False) -> None:
        """Metrics and scores go with it. `force` removes a run left RUNNING by a crash."""
        with self._db() as db:
            if self._status(db, run_id) is RunStatus.RUNNING and not force:
                raise RunInProgressError(f"run {run_id} is still running")
            db.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))

    # ---------------------------------------------------------------- reading

    def _all(self, sql: str, *args) -> list[dict]:
        db = self._connect()
        try:
            return [dict(r) for r in db.execute(sql, args)]
        finally:
            db.close()

    def list_projects(self) -> list[dict]:
        return self._all(
            "SELECT p.*, COUNT(r.run_id) AS runs, MAX(r.created_at) AS last_run "
            "FROM projects p LEFT JOIN runs r USING (project_id) "
            "GROUP BY p.project_id ORDER BY last_run DESC, p.project_id DESC")

    def list_runs(self, project_id: int) -> list[dict]:
        return self._all(
            "SELECT r.*, (SELECT COUNT(*) FROM metrics m WHERE m.run_id = r.run_id AND m.verdict = 'worse') "
            "AS regressions FROM runs r WHERE project_id = ? ORDER BY run_id DESC", project_id)

    def get_run(self, run_id: int) -> dict:
        rows = self._all("SELECT * FROM runs WHERE run_id = ?", run_id)
        if not rows:
            raise RunNotFoundError(f"run {run_id} does not exist")
        return rows[0]

    def get_metrics(self, run_id: int) -> list[MetricResult]:
        self.get_run(run_id)
        rows = self._all("SELECT * FROM metrics WHERE run_id = ? ORDER BY metric_id", run_id)
        for r in rows:
            del r["metric_id"], r["run_id"]
            if r["higher_is_better"] is not None:
                r["higher_is_better"] = bool(r["higher_is_better"])
        return [MetricResult(**r) for r in rows]

    def get_samples(self, run_id: int, metric: str | None = None) -> list[dict]:
        """Per-prompt scores and answers of one metric, or of all of them."""
        self.get_run(run_id)
        return self._all("SELECT metric, probe_id, base_score, ft_score, base_answer, ft_answer, prompt, expected "
                         "FROM sample_scores WHERE run_id = ? AND (metric = ? OR ? IS NULL) "
                         "ORDER BY metric, probe_id", run_id, metric, metric)
