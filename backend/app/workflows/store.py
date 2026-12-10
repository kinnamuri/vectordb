import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, select

from app.db.sqlite import (
    create_sqlite_engine,
    create_sqlite_session_factory,
    ensure_sqlite_columns,
)
from app.workflows.db_models import WorkflowBase, WorkflowRow, WorkflowRunRow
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
    """SQLAlchemy ORM persistence layer for workflow definitions and execution history."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._engine = create_sqlite_engine(db_path)
        self._session_factory = create_sqlite_session_factory(self._engine)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            WorkflowBase.metadata.create_all(self._engine)
            ensure_sqlite_columns(
                self._engine,
                "workflow_runs",
                {
                    "trace_id": "TEXT",
                    "total_cost_usd": "REAL NOT NULL DEFAULT 0.0",
                    "total_input_tokens": "INTEGER NOT NULL DEFAULT 0",
                    "total_output_tokens": "INTEGER NOT NULL DEFAULT 0",
                },
            )

    def close(self) -> None:
        with self._lock:
            self._engine.dispose()

    def list_workflows(self) -> list[WorkflowSummary]:
        with self._lock, self._session_factory() as session:
            rows = session.scalars(
                select(WorkflowRow).order_by(WorkflowRow.updated_at.desc())
            ).all()

        summaries: list[WorkflowSummary] = []
        for row in rows:
            payload = WorkflowDefinitionPayload.model_validate_json(row.definition_json)
            summaries.append(
                WorkflowSummary(
                    id=row.id,
                    name=row.name,
                    description=row.description,
                    step_count=len(payload.steps),
                    entry_step_id=payload.entry_step_id,
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                )
            )
        return summaries

    def get_workflow(self, workflow_id: str) -> WorkflowDefinition:
        with self._lock, self._session_factory() as session:
            row = session.get(WorkflowRow, workflow_id)
        if row is None:
            raise WorkflowNotFoundError(f"Workflow '{workflow_id}' does not exist.")
        payload = WorkflowDefinitionPayload.model_validate_json(row.definition_json)
        return WorkflowDefinition(
            id=row.id,
            created_at=row.created_at,
            updated_at=row.updated_at,
            **payload.model_dump(),
        )

    def create_workflow(self, payload: WorkflowDefinitionPayload) -> WorkflowDefinition:
        workflow_id = uuid4().hex[:12]
        now = _utc_now_iso()
        row = WorkflowRow(
            id=workflow_id,
            name=payload.name,
            description=payload.description,
            definition_json=payload.model_dump_json(),
            created_at=now,
            updated_at=now,
        )
        with self._lock, self._session_factory() as session:
            session.add(row)
            session.commit()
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
        with self._lock, self._session_factory() as session:
            row = session.get(WorkflowRow, workflow_id)
            if row is None:
                raise WorkflowNotFoundError(f"Workflow '{workflow_id}' does not exist.")
            created_at = row.created_at
            row.name = payload.name
            row.description = payload.description
            row.definition_json = definition_json
            row.updated_at = now
            session.commit()
        return WorkflowDefinition(
            id=workflow_id,
            created_at=created_at,
            updated_at=now,
            **payload.model_dump(),
        )

    def delete_workflow(self, workflow_id: str) -> None:
        with self._lock, self._session_factory() as session:
            result = session.execute(
                delete(WorkflowRow).where(WorkflowRow.id == workflow_id)
            )
            session.commit()
        if (result.rowcount or 0) == 0:
            raise WorkflowNotFoundError(f"Workflow '{workflow_id}' does not exist.")

    def create_run(
        self,
        workflow_id: str,
        workflow_name: str,
        input_text: str,
        collection_name: str,
        trace_id: str | None = None,
    ) -> WorkflowRunRecord:
        run_id = uuid4().hex[:12]
        started_at = _utc_now_iso()
        row = WorkflowRunRow(
            id=run_id,
            workflow_id=workflow_id,
            workflow_name=workflow_name,
            status="running",
            input_text=input_text,
            collection_name=collection_name,
            final_output_json=None,
            step_traces_json="[]",
            trace_id=trace_id,
            total_cost_usd=0.0,
            total_input_tokens=0,
            total_output_tokens=0,
            error=None,
            started_at=started_at,
            completed_at=None,
            duration_ms=None,
        )
        with self._lock, self._session_factory() as session:
            session.add(row)
            session.commit()
        return self._row_to_run(row)

    def finalize_run(
        self,
        run_id: str,
        status: str,
        final_output: Any,
        step_traces: list[StepTrace],
        error: str | None,
        duration_ms: int,
        trace_id: str | None = None,
    ) -> WorkflowRunRecord:
        completed_at = _utc_now_iso()
        final_output_json = (
            json.dumps(final_output, default=str) if final_output is not None else None
        )
        traces_json = json.dumps([trace.model_dump() for trace in step_traces], default=str)
        total_cost = round(sum(float(t.cost_usd or 0.0) for t in step_traces), 8)
        total_in = sum(int((t.usage or {}).get("input_tokens", 0)) for t in step_traces)
        total_out = sum(int((t.usage or {}).get("output_tokens", 0)) for t in step_traces)

        with self._lock, self._session_factory() as session:
            row = session.get(WorkflowRunRow, run_id)
            if row is None:
                raise WorkflowRunNotFoundError(f"Workflow run '{run_id}' does not exist.")
            row.status = status
            row.final_output_json = final_output_json
            row.step_traces_json = traces_json
            if trace_id is not None:
                row.trace_id = trace_id
            row.total_cost_usd = total_cost
            row.total_input_tokens = total_in
            row.total_output_tokens = total_out
            row.error = error
            row.completed_at = completed_at
            row.duration_ms = duration_ms
            session.commit()
            return self._row_to_run(row)

    def _row_to_run(self, row: WorkflowRunRow) -> WorkflowRunRecord:
        final_output = (
            json.loads(row.final_output_json) if row.final_output_json is not None else None
        )
        traces_raw = json.loads(row.step_traces_json)
        traces = [StepTrace.model_validate(item) for item in traces_raw]
        return WorkflowRunRecord(
            id=row.id,
            workflow_id=row.workflow_id,
            workflow_name=row.workflow_name,
            status=row.status,  # type: ignore[arg-type]
            input_text=row.input_text,
            collection_name=row.collection_name,
            final_output=final_output,
            step_traces=traces,
            trace_id=row.trace_id,
            total_cost_usd=float(row.total_cost_usd or 0.0),
            total_input_tokens=int(row.total_input_tokens or 0),
            total_output_tokens=int(row.total_output_tokens or 0),
            error=row.error,
            started_at=row.started_at,
            completed_at=row.completed_at,
            duration_ms=row.duration_ms,
        )

    def list_runs(self, workflow_id: str, limit: int = 25) -> list[WorkflowRunRecord]:
        self.get_workflow(workflow_id)
        with self._lock, self._session_factory() as session:
            rows = session.scalars(
                select(WorkflowRunRow)
                .where(WorkflowRunRow.workflow_id == workflow_id)
                .order_by(WorkflowRunRow.started_at.desc())
                .limit(limit)
            ).all()
        return [self._row_to_run(row) for row in rows]

    def get_run(self, run_id: str) -> WorkflowRunRecord:
        with self._lock, self._session_factory() as session:
            row = session.get(WorkflowRunRow, run_id)
        if row is None:
            raise WorkflowRunNotFoundError(f"Workflow run '{run_id}' does not exist.")
        return self._row_to_run(row)
