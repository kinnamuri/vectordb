import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from sqlalchemy import delete, select

from app.db.sqlite import create_sqlite_engine, create_sqlite_session_factory
from app.evals.db_models import EvalBase, EvalDatasetRow, EvalRunRow
from app.evals.schemas import (
    EvalCaseResult,
    EvalDatasetPayload,
    EvalDatasetRecord,
    EvalDatasetSummary,
    EvalRunRecord,
)


class EvalDatasetNotFoundError(LookupError):
    """Raised when a requested eval dataset does not exist."""


class EvalRunNotFoundError(LookupError):
    """Raised when a requested eval run record does not exist."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvalStore:
    """SQLAlchemy ORM persistence layer for Pydantic Evals datasets and reports."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._engine = create_sqlite_engine(db_path)
        self._session_factory = create_sqlite_session_factory(self._engine)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            EvalBase.metadata.create_all(self._engine)

    def close(self) -> None:
        with self._lock:
            self._engine.dispose()

    def list_datasets(self) -> list[EvalDatasetSummary]:
        with self._lock, self._session_factory() as session:
            rows = session.scalars(
                select(EvalDatasetRow).order_by(EvalDatasetRow.updated_at.desc())
            ).all()

        summaries: list[EvalDatasetSummary] = []
        for row in rows:
            payload = EvalDatasetPayload.model_validate_json(row.payload_json)
            summaries.append(
                EvalDatasetSummary(
                    id=row.id,
                    name=row.name,
                    description=row.description,
                    target_type=row.target_type,  # type: ignore[arg-type]
                    workflow_id=payload.workflow_id,
                    collection_name=payload.collection_name,
                    case_count=len(payload.cases),
                    evaluator_count=len(payload.evaluators),
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                )
            )
        return summaries

    def get_dataset(self, dataset_id: str) -> EvalDatasetRecord:
        with self._lock, self._session_factory() as session:
            row = session.get(EvalDatasetRow, dataset_id)
        if row is None:
            raise EvalDatasetNotFoundError(f"Eval dataset '{dataset_id}' does not exist.")
        payload = EvalDatasetPayload.model_validate_json(row.payload_json)
        return EvalDatasetRecord(
            id=row.id,
            created_at=row.created_at,
            updated_at=row.updated_at,
            **payload.model_dump(),
        )

    def create_dataset(self, payload: EvalDatasetPayload) -> EvalDatasetRecord:
        dataset_id = uuid4().hex[:12]
        now = _utc_now_iso()
        row = EvalDatasetRow(
            id=dataset_id,
            name=payload.name,
            description=payload.description,
            target_type=payload.target_type,
            payload_json=payload.model_dump_json(),
            created_at=now,
            updated_at=now,
        )
        with self._lock, self._session_factory() as session:
            session.add(row)
            session.commit()
        return EvalDatasetRecord(
            id=dataset_id,
            created_at=now,
            updated_at=now,
            **payload.model_dump(),
        )

    def update_dataset(self, dataset_id: str, payload: EvalDatasetPayload) -> EvalDatasetRecord:
        now = _utc_now_iso()
        payload_json = payload.model_dump_json()
        with self._lock, self._session_factory() as session:
            row = session.get(EvalDatasetRow, dataset_id)
            if row is None:
                raise EvalDatasetNotFoundError(f"Eval dataset '{dataset_id}' does not exist.")
            created_at = row.created_at
            row.name = payload.name
            row.description = payload.description
            row.target_type = payload.target_type
            row.payload_json = payload_json
            row.updated_at = now
            session.commit()
        return EvalDatasetRecord(
            id=dataset_id,
            created_at=created_at,
            updated_at=now,
            **payload.model_dump(),
        )

    def delete_dataset(self, dataset_id: str) -> None:
        with self._lock, self._session_factory() as session:
            result = session.execute(
                delete(EvalDatasetRow).where(EvalDatasetRow.id == dataset_id)
            )
            session.commit()
        if (result.rowcount or 0) == 0:
            raise EvalDatasetNotFoundError(f"Eval dataset '{dataset_id}' does not exist.")

    def save_run(self, run: EvalRunRecord) -> EvalRunRecord:
        row = EvalRunRow(
            id=run.id,
            dataset_id=run.dataset_id,
            dataset_name=run.dataset_name,
            target_type=run.target_type,
            workflow_id=run.workflow_id,
            collection_name=run.collection_name,
            status=run.status,
            total_cases=run.total_cases,
            passed_cases=run.passed_cases,
            pass_rate=run.pass_rate,
            avg_duration_ms=run.avg_duration_ms,
            total_cost_usd=run.total_cost_usd,
            case_results_json=json.dumps([c.model_dump() for c in run.case_results], default=str),
            trace_id=run.trace_id,
            started_at=run.started_at,
            completed_at=run.completed_at,
            duration_ms=run.duration_ms,
            error=run.error,
        )
        with self._lock, self._session_factory() as session:
            session.add(row)
            session.commit()
        return run

    @staticmethod
    def _row_to_run(row: EvalRunRow) -> EvalRunRecord:
        case_results = [
            EvalCaseResult.model_validate(c) for c in json.loads(row.case_results_json)
        ]
        return EvalRunRecord(
            id=row.id,
            dataset_id=row.dataset_id,
            dataset_name=row.dataset_name,
            target_type=row.target_type,  # type: ignore[arg-type]
            workflow_id=row.workflow_id,
            collection_name=row.collection_name,
            status=row.status,  # type: ignore[arg-type]
            total_cases=int(row.total_cases),
            passed_cases=int(row.passed_cases),
            pass_rate=float(row.pass_rate),
            avg_duration_ms=float(row.avg_duration_ms),
            total_cost_usd=float(row.total_cost_usd),
            case_results=case_results,
            trace_id=row.trace_id,
            started_at=row.started_at,
            completed_at=row.completed_at,
            duration_ms=int(row.duration_ms),
            error=row.error,
        )

    def list_runs(self, dataset_id: str, limit: int = 25) -> list[EvalRunRecord]:
        self.get_dataset(dataset_id)
        with self._lock, self._session_factory() as session:
            rows = session.scalars(
                select(EvalRunRow)
                .where(EvalRunRow.dataset_id == dataset_id)
                .order_by(EvalRunRow.started_at.desc())
                .limit(limit)
            ).all()
        return [self._row_to_run(r) for r in rows]

    def get_run(self, run_id: str) -> EvalRunRecord:
        with self._lock, self._session_factory() as session:
            row = session.get(EvalRunRow, run_id)
        if row is None:
            raise EvalRunNotFoundError(f"Eval run '{run_id}' does not exist.")
        return self._row_to_run(row)
