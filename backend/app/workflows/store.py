import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.workflows.schemas import (
    StepTrace,
    WorkflowDefinition,
    WorkflowDefinitionPayload,
    WorkflowRunRecord,
    WorkflowSummary,
)


class WorkflowNotFoundError(LookupError):
    """Raised when a requested workflow definition does not exist."""


class WorkflowRunNotFoundError(LookupError):
    """Raised when a requested workflow run record does not exist."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class WorkflowStore:
    """SQLite persistence layer for custom workflow definitions and execution history."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workflows (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    definition_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    id TEXT PRIMARY KEY,
                    workflow_id TEXT NOT NULL,
                    workflow_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    input_text TEXT NOT NULL,
                    collection_name TEXT NOT NULL,
                    final_output_json TEXT,
                    step_traces_json TEXT NOT NULL,
                    error TEXT,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    duration_ms INTEGER,
                    FOREIGN KEY (workflow_id) REFERENCES workflows(id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_workflow_runs_workflow_started
                ON workflow_runs (workflow_id, started_at DESC)
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def list_workflows(self) -> list[WorkflowSummary]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, name, description, definition_json, created_at, updated_at
                FROM workflows
                ORDER BY updated_at DESC
                """
            ).fetchall()

        summaries: list[WorkflowSummary] = []
        for row in rows:
            payload = json.loads(row["definition_json"])
            summaries.append(
                WorkflowSummary(
                    id=row["id"],
                    name=row["name"],
                    description=row["description"],
                    step_count=len(payload.get("steps", [])),
                    entry_step_id=payload.get("entry_step_id", ""),
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
            )
        return summaries

    def get_workflow(self, workflow_id: str) -> WorkflowDefinition:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, definition_json, created_at, updated_at
                FROM workflows
                WHERE id = ?
                """,
                (workflow_id,),
            ).fetchone()
        if row is None:
            raise WorkflowNotFoundError(f"Workflow '{workflow_id}' does not exist.")
        payload = json.loads(row["definition_json"])
        return WorkflowDefinition(
            id=row["id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            **payload,
        )

    def create_workflow(self, payload: WorkflowDefinitionPayload) -> WorkflowDefinition:
        workflow_id = uuid4().hex[:12]
        now = _utc_now_iso()
        definition_json = payload.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO workflows (
                    id, name, description, definition_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (workflow_id, payload.name, payload.description, definition_json, now, now),
            )
            self._conn.commit()
        return WorkflowDefinition(
            id=workflow_id,
            created_at=now,
            updated_at=now,
            **payload.model_dump(),
        )

    def update_workflow(
        self, workflow_id: str, payload: WorkflowDefinitionPayload
    ) -> WorkflowDefinition:
        now = _utc_now_iso()
        definition_json = payload.model_dump_json()
        with self._lock:
            row = self._conn.execute(
                "SELECT created_at FROM workflows WHERE id = ?",
                (workflow_id,),
            ).fetchone()
            if row is None:
                raise WorkflowNotFoundError(f"Workflow '{workflow_id}' does not exist.")
            created_at = row["created_at"]
            self._conn.execute(
                """
                UPDATE workflows
                SET name = ?, description = ?, definition_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (payload.name, payload.description, definition_json, now, workflow_id),
            )
            self._conn.commit()
        return WorkflowDefinition(
            id=workflow_id,
            created_at=created_at,
            updated_at=now,
            **payload.model_dump(),
        )

    def delete_workflow(self, workflow_id: str) -> None:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM workflows WHERE id = ?", (workflow_id,))
            self._conn.commit()
        if cursor.rowcount == 0:
            raise WorkflowNotFoundError(f"Workflow '{workflow_id}' does not exist.")

    def create_run(
        self,
        workflow_id: str,
        workflow_name: str,
        input_text: str,
        collection_name: str,
    ) -> WorkflowRunRecord:
        run_id = uuid4().hex[:12]
        started_at = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO workflow_runs (
                    id, workflow_id, workflow_name, status, input_text,
                    collection_name, final_output_json, step_traces_json,
                    error, started_at, completed_at, duration_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, NULL, '[]', NULL, ?, NULL, NULL)
                """,
                (
                    run_id,
                    workflow_id,
                    workflow_name,
                    "running",
                    input_text,
                    collection_name,
                    started_at,
                ),
            )
            self._conn.commit()
        return WorkflowRunRecord(
            id=run_id,
            workflow_id=workflow_id,
            workflow_name=workflow_name,
            status="running",
            input_text=input_text,
            collection_name=collection_name,
            final_output=None,
            step_traces=[],
            error=None,
            started_at=started_at,
            completed_at=None,
            duration_ms=None,
        )

    def finalize_run(
        self,
        run_id: str,
        status: str,
        final_output: Any,
        step_traces: list[StepTrace],
        error: str | None,
        duration_ms: int,
    ) -> WorkflowRunRecord:
        completed_at = _utc_now_iso()
        final_output_json = (
            json.dumps(final_output, default=str) if final_output is not None else None
        )
        traces_json = json.dumps([trace.model_dump() for trace in step_traces], default=str)
        with self._lock:
            self._conn.execute(
                """
                UPDATE workflow_runs
                SET status = ?, final_output_json = ?, step_traces_json = ?,
                    error = ?, completed_at = ?, duration_ms = ?
                WHERE id = ?
                """,
                (status, final_output_json, traces_json, error, completed_at, duration_ms, run_id),
            )
            self._conn.commit()
        return self.get_run(run_id)

    def _row_to_run(self, row: sqlite3.Row) -> WorkflowRunRecord:
        final_output = (
            json.loads(row["final_output_json"]) if row["final_output_json"] is not None else None
        )
        traces_raw = json.loads(row["step_traces_json"])
        traces = [StepTrace(**item) for item in traces_raw]
        return WorkflowRunRecord(
            id=row["id"],
            workflow_id=row["workflow_id"],
            workflow_name=row["workflow_name"],
            status=row["status"],
            input_text=row["input_text"],
            collection_name=row["collection_name"],
            final_output=final_output,
            step_traces=traces,
            error=row["error"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            duration_ms=row["duration_ms"],
        )

    def list_runs(self, workflow_id: str, limit: int = 25) -> list[WorkflowRunRecord]:
        self.get_workflow(workflow_id)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM workflow_runs
                WHERE workflow_id = ?
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (workflow_id, limit),
            ).fetchall()
        return [self._row_to_run(row) for row in rows]

    def get_run(self, run_id: str) -> WorkflowRunRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM workflow_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise WorkflowRunNotFoundError(f"Workflow run '{run_id}' does not exist.")
        return self._row_to_run(row)
