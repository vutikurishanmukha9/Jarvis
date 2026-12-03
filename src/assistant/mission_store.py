"""Durable host-local mission checkpoints and execution leases."""

import hashlib
import json
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from filelock import FileLock, Timeout

from ..config import WORKSPACE_DIR
from ..execution_context import owner_directory


class MissionError(ValueError):
    """A mission cannot be loaded or run in its current state."""


@dataclass
class SavedMission:
    id: str
    goal: str
    plan: dict[str, Any]


@dataclass(frozen=True)
class MissionArtifact:
    name: str
    path: Path
    task_id: str
    state: str
    delivery: str
    digest: str

    def verified(self) -> bool:
        if self.state != "ready" or not self.digest or self.path.is_symlink():
            return False
        try:
            with self.path.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest() == self.digest
        except OSError:
            return False


class MissionStore:
    def __init__(self, path: Path = Path("logs/missions.db"), workspace: Path | None = None) -> None:
        self.path = path
        self.workspace = workspace or (WORKSPACE_DIR if path == Path("logs/missions.db") else path.parent / "workspace")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS missions (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, goal TEXT NOT NULL,
                    status TEXT NOT NULL, plan TEXT NOT NULL, updated REAL NOT NULL
                )"""
            )
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS mission_artifacts (
                    mission_id TEXT NOT NULL, name TEXT NOT NULL, task_id TEXT NOT NULL,
                    state TEXT NOT NULL, digest TEXT NOT NULL DEFAULT '',
                    delivery TEXT NOT NULL DEFAULT 'pending',
                    PRIMARY KEY (mission_id, name)
                );
                CREATE TABLE IF NOT EXISTS mission_cancellations (mission_id TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS mission_attempts (
                    mission_id TEXT NOT NULL, task_id TEXT NOT NULL, attempt INTEGER NOT NULL,
                    outcome TEXT NOT NULL, duration_seconds REAL, recorded REAL NOT NULL,
                    PRIMARY KEY (mission_id, task_id, attempt)
                );
                """
            )

    def create(self, goal: str, plan: dict[str, Any], *, owner: str = "local") -> str:
        mission_id = uuid4().hex
        initial_plan = {
            **plan,
            "status": "planned",
            "tasks": [{**task, "status": "pending", "attempts": 0, "result": ""} for task in plan["tasks"]],
        }
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO missions (id, owner, goal, status, plan, updated) VALUES (?, ?, ?, ?, ?, ?)",
                (mission_id, owner, goal, "planned", json.dumps(initial_plan), time.time()),
            )
        return mission_id

    def get(self, mission_id: str, *, owner: str = "local") -> SavedMission:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT goal, plan FROM missions WHERE id = ? AND owner = ?", (mission_id, owner)
            ).fetchone()
        if row is None:
            raise MissionError("Mission not found.")
        return SavedMission(mission_id, row[0], json.loads(row[1]))

    def list_incomplete(self, *, owner: str = "local", limit: int = 20) -> list[SavedMission]:
        return self.list_recent(owner=owner, limit=limit, include_completed=False)

    def list_recent(
        self, *, owner: str = "local", limit: int = 20, include_completed: bool = True
    ) -> list[SavedMission]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT id, goal, plan FROM missions WHERE owner = ? AND (? OR status != 'completed') "
                "ORDER BY updated DESC LIMIT ?",
                (owner, include_completed, limit),
            ).fetchall()
        return [SavedMission(mission_id, goal, json.loads(plan)) for mission_id, goal, plan in rows]

    def save(self, mission_id: str, plan: dict[str, Any], *, owner: str = "local") -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            update = db.execute(
                "UPDATE missions SET status = ?, plan = ?, updated = ? WHERE id = ? AND owner = ?",
                (plan["status"], json.dumps(plan), time.time(), mission_id, owner),
            )
            if update.rowcount != 1:
                raise MissionError("Mission not found.")

    def workspace_for(self, mission_id: str, owner: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", mission_id):
            raise MissionError("Invalid mission ID.")
        root = (
            self.workspace if owner == "local" else owner_directory(self.workspace.parent / "private-workspaces", owner)
        )
        if root.is_symlink():
            raise MissionError("Mission workspace must be a regular directory.")
        path = root.resolve() / "missions" / mission_id
        if path.resolve() != path:
            raise MissionError("Mission workspace must be a regular directory.")
        return path

    def record_artifact(self, mission_id: str, owner: str, task_id: str, path: Path, state: str) -> None:
        self.get(mission_id, owner=owner)
        root = self.workspace_for(mission_id, owner)
        name = path.resolve().relative_to(root).as_posix()
        digest = ""
        if state == "ready":
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        with closing(sqlite3.connect(self.path)) as db, db:
            artifact = db.execute(
                """INSERT INTO mission_artifacts (mission_id, name, task_id, state, digest)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT (mission_id, name) DO UPDATE SET
                       task_id=excluded.task_id, state=excluded.state,
                       delivery=CASE WHEN excluded.state='ready' AND digest!=excluded.digest
                           AND delivery='sent' THEN 'pending' ELSE delivery END,
                       digest=CASE WHEN excluded.state='ready' THEN excluded.digest ELSE digest END
                   WHERE task_id=excluded.task_id""",
                (mission_id, name, task_id, state, digest),
            )
            if artifact.rowcount != 1:
                raise MissionError("This output filename belongs to a different mission step.")

    def artifacts(self, mission_id: str, *, owner: str = "local") -> list[MissionArtifact]:
        self.get(mission_id, owner=owner)
        root = self.workspace_for(mission_id, owner)
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT name, task_id, state, delivery, digest FROM mission_artifacts WHERE mission_id=? ORDER BY name",
                (mission_id,),
            ).fetchall()
        return [
            MissionArtifact(name, root / name, task_id, state, delivery, digest)
            for name, task_id, state, delivery, digest in rows
            if (root / name).resolve().is_relative_to(root)
        ]

    def begin_delivery(self, mission_id: str, name: str, *, owner: str, retry_unknown: bool = False) -> bool:
        self.get(mission_id, owner=owner)
        with closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute(
                """UPDATE mission_artifacts SET delivery='sending'
                   WHERE mission_id=? AND name=? AND state='ready'
                   AND (delivery='pending' OR (? AND delivery IN ('sending','unknown')))""",
                (mission_id, name, retry_unknown),
            )
            return cursor.rowcount == 1

    def finish_delivery(self, mission_id: str, name: str, *, owner: str, confirmed: bool) -> None:
        self.get(mission_id, owner=owner)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "UPDATE mission_artifacts SET delivery=? WHERE mission_id=? AND name=? AND delivery='sending'",
                ("sent" if confirmed else "unknown", mission_id, name),
            )

    def request_cancel(self, mission_id: str, *, owner: str = "local") -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute(
                """INSERT OR IGNORE INTO mission_cancellations
                   SELECT id FROM missions WHERE id=? AND owner=? AND status!='completed'""",
                (mission_id, owner),
            )
            if (
                not cursor.rowcount
                and db.execute(
                    "SELECT 1 FROM missions WHERE id=? AND owner=? AND status!='completed'", (mission_id, owner)
                ).fetchone()
                is None
            ):
                raise MissionError("No active mission was found.")

    def record_attempt(
        self, mission_id: str, owner: str, task_id: str, attempt: int, outcome: str, duration: float | None
    ) -> None:
        self.get(mission_id, owner=owner)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """INSERT INTO mission_attempts VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT (mission_id, task_id, attempt) DO UPDATE SET
                       outcome=excluded.outcome, duration_seconds=excluded.duration_seconds""",
                (mission_id, task_id, attempt, outcome, duration, time.time()),
            )

    def clear_cancel(self, mission_id: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM mission_cancellations WHERE mission_id=?", (mission_id,))

    def is_cancelled(self, mission_id: str) -> bool:
        with closing(sqlite3.connect(self.path)) as db:
            return (
                db.execute("SELECT 1 FROM mission_cancellations WHERE mission_id=?", (mission_id,)).fetchone()
                is not None
            )

    @contextmanager
    def claim(self, mission_id: str) -> Iterator[None]:
        if not re.fullmatch(r"[0-9a-f]{32}", mission_id):
            raise MissionError("Invalid mission ID.")
        lock = FileLock(self.path.with_name(f"{self.path.name}.{mission_id}.lock"))
        try:
            lock.acquire(timeout=0)
        except Timeout as exc:
            raise MissionError("This mission is already running.") from exc
        try:
            yield
        finally:
            lock.release()
