"""Persistence for runs and results (SQLite or Postgres via SQLAlchemy)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Connection, Engine, create_engine, delete, event, func, inspect, select, text
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.orm import Session, sessionmaker

from llm_eval.calibration import HumanLabel
from llm_eval.errors import NotFoundError
from llm_eval.results import CaseResult, RunReport, RunSummary, Score
from llm_eval.storage.models import Base, HumanLabelRow, ResultRow, RunRow


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _pragmas(conn: Any, _record: Any) -> None:
            cur = conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            if ":memory:" not in url:
                cur.execute("PRAGMA journal_mode=WAL")
            cur.close()

        return engine
    return create_engine(url, pool_pre_ping=True)


def add_missing_columns(engine: Engine) -> list[str]:
    """``ALTER TABLE ... ADD COLUMN`` for every model column the live table lacks."""
    added: list[str] = []
    live = inspect(engine)
    for table in Base.metadata.sorted_tables:
        if not live.has_table(table.name):
            continue
        existing = {c["name"] for c in live.get_columns(table.name)}
        for column in table.columns:
            if column.name in existing:
                continue
            if column.primary_key or not column.nullable:
                raise RuntimeError(
                    f"cannot add required column {table.name}.{column.name} in place"
                )
            ddl = column.type.compile(dialect=engine.dialect)
            with engine.begin() as conn:
                conn.execute(text(f'ALTER TABLE {table.name} ADD COLUMN "{column.name}" {ddl}'))
            added.append(f"{table.name}.{column.name}")
    return added


def add_reviewer_to_label_key(engine: Engine) -> bool:
    """Rebuild ``human_labels`` from before labels had a reviewer; old labels stay unnamed.

    The reviewer is part of the primary key, which SQLite cannot alter, so the rows move to
    a new table. One transaction under a lock: a crash leaves the old table as it was, and
    of several processes starting at once only one does the work.
    """

    def outdated(on: Engine | Connection) -> bool:
        return "reviewer" not in {c["name"] for c in inspect(on).get_columns(table.name)}

    table = Base.metadata.tables[HumanLabelRow.__tablename__]
    if not outdated(engine):
        return False
    with engine.begin() as conn:
        if engine.dialect.name == "sqlite":
            # pysqlite does not open a transaction for DDL by itself
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        else:
            conn.execute(text("SELECT pg_advisory_xact_lock(hashtext('llm_eval.human_labels'))"))
        if not outdated(conn):
            return False
        old = f"{table.name}_without_reviewer"
        conn.execute(text(f"ALTER TABLE {table.name} RENAME TO {old}"))
        table.create(conn)
        columns = "suite_name, scorer, key, case_id, passed, note, updated_at"
        conn.execute(
            text(f"INSERT INTO {table.name} ({columns}, reviewer) SELECT {columns}, '' FROM {old}")
        )
        conn.execute(text(f"DROP TABLE {old}"))
    return True


def _aware(dt: datetime | None) -> datetime | None:
    # SQLite drops tzinfo; everything is stored in UTC.
    if dt is not None and dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


class Repository:
    def __init__(self, url_or_engine: str | Engine) -> None:
        self.engine = (
            make_engine(url_or_engine) if isinstance(url_or_engine, str) else url_or_engine
        )
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    def create_schema(self) -> None:
        """Create missing tables, then bring tables of earlier releases up to date.

        New columns are nullable and added in place. The one key that changed has its own
        step, so no migration tool is needed.
        """
        Base.metadata.create_all(self.engine)
        add_reviewer_to_label_key(self.engine)
        add_missing_columns(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        with self._sessions.begin() as s:
            yield s

    # ------------------------------------------------------------------ writes

    def start_run(
        self,
        run_id: str,
        suite_name: str,
        suite_hash: str,
        *,
        label: str | None = None,
        git_sha: str | None = None,
        git_branch: str | None = None,
    ) -> None:
        with self.session() as s:
            s.add(
                RunRow(
                    id=run_id,
                    suite_name=suite_name,
                    suite_hash=suite_hash,
                    status="running",
                    label=label,
                    git_sha=git_sha,
                    git_branch=git_branch,
                    created_at=datetime.now(UTC),
                    weights={},
                    summary={},
                )
            )

    def fail_run(self, run_id: str, error: str) -> None:
        with self.session() as s:
            row = s.get(RunRow, run_id)
            if row is None:
                raise NotFoundError(f"run {run_id!r} not found")
            row.status = "failed"
            row.error = error
            row.finished_at = datetime.now(UTC)

    def save_report(self, report: RunReport) -> None:
        """Insert a finished run, or complete one created by ``start_run``."""
        with self.session() as s:
            row = s.get(RunRow, report.id)
            if row is None:
                row = RunRow(id=report.id, created_at=report.created_at)
                s.add(row)
            else:
                s.execute(delete(ResultRow).where(ResultRow.run_id == report.id))
            row.suite_name = report.suite_name
            row.suite_hash = report.suite_hash
            row.status = report.status
            row.label = report.label if report.label is not None else row.label
            row.git_sha = report.git_sha if report.git_sha is not None else row.git_sha
            row.git_branch = report.git_branch if report.git_branch is not None else row.git_branch
            row.finished_at = report.finished_at
            row.duration_s = report.duration_s
            row.error = report.error
            row.overall = report.summary.overall
            row.pass_rate = report.summary.pass_rate
            row.weights = dict(report.weights)
            row.summary = report.summary.model_dump(mode="json")
            s.add_all(
                ResultRow(
                    run_id=report.id,
                    case_id=r.case_id,
                    prompt_id=r.prompt_id,
                    model_id=r.model_id,
                    repeat=r.repeat,
                    vars=r.vars,
                    expected=r.expected,
                    rendered_prompt=r.rendered_prompt,
                    output=r.output,
                    error=r.error,
                    latency_ms=r.latency_ms,
                    input_tokens=r.input_tokens,
                    output_tokens=r.output_tokens,
                    cost_usd=r.cost_usd,
                    judge_cost_usd=r.judge_cost_usd,
                    cached=r.cached,
                    overall=r.overall(report.weights),
                    passed=r.passed,
                    scores={k: v.model_dump(mode="json") for k, v in r.scores.items()},
                )
                for r in report.results
            )

    def delete_run(self, run_id: str) -> None:
        with self.session() as s:
            row = s.get(RunRow, run_id)
            if row is None:
                raise NotFoundError(f"run {run_id!r} not found")
            s.delete(row)

    # ------------------------------------------------------------------ human labels

    def save_labels(self, labels: Iterable[HumanLabel]) -> int:
        """Insert labels, replacing earlier verdicts by the same reviewer. All or nothing."""
        now = datetime.now(UTC)
        rows = [
            {
                "suite_name": x.suite,
                "scorer": x.scorer,
                "key": x.key,
                "reviewer": x.reviewer,
                "case_id": x.case_id,
                "passed": x.passed,
                "note": x.note,
                "updated_at": now,
            }
            for x in labels
        ]
        if not rows:
            return 0
        # One atomic upsert per row, so saving one answer from two tabs cannot collide.
        insert = postgresql.insert if self.engine.dialect.name == "postgresql" else sqlite.insert
        stmt = insert(HumanLabelRow)
        stmt = stmt.on_conflict_do_update(
            index_elements=["suite_name", "scorer", "key", "reviewer"],
            set_={c: stmt.excluded[c] for c in ("case_id", "passed", "note", "updated_at")},
        )
        with self.session() as s:
            s.execute(stmt, rows)
        return len(rows)

    def delete_label(self, suite_name: str, scorer: str, key: str, reviewer: str = "") -> None:
        with self.session() as s:
            row = s.get(HumanLabelRow, (suite_name, scorer, key, reviewer))
            if row is None:
                raise NotFoundError("that answer has no label from this reviewer")
            s.delete(row)

    def labels(self, suite_name: str, scorer: str | None = None) -> list[HumanLabel]:
        stmt = select(HumanLabelRow).where(HumanLabelRow.suite_name == suite_name)
        if scorer is not None:
            stmt = stmt.where(HumanLabelRow.scorer == scorer)
        stmt = stmt.order_by(
            HumanLabelRow.scorer, HumanLabelRow.case_id, HumanLabelRow.key, HumanLabelRow.reviewer
        )
        with self.session() as s:
            return [
                HumanLabel(
                    suite=r.suite_name,
                    scorer=r.scorer,
                    case_id=r.case_id,
                    key=r.key,
                    reviewer=r.reviewer,
                    passed=r.passed,
                    note=r.note,
                )
                for r in s.scalars(stmt)
            ]

    # ------------------------------------------------------------------ reads

    @staticmethod
    def _to_report(row: RunRow, results: list[ResultRow] | None) -> RunReport:
        return RunReport(
            id=row.id,
            suite_name=row.suite_name,
            suite_hash=row.suite_hash,
            status=row.status,
            label=row.label,
            git_sha=row.git_sha,
            git_branch=row.git_branch,
            created_at=_aware(row.created_at) or datetime.now(UTC),
            finished_at=_aware(row.finished_at),
            duration_s=row.duration_s,
            error=row.error,
            weights=row.weights or {},
            summary=RunSummary.model_validate(row.summary or {}),
            results=[
                CaseResult(
                    case_id=r.case_id,
                    prompt_id=r.prompt_id,
                    model_id=r.model_id,
                    repeat=r.repeat or 0,
                    vars=r.vars or {},
                    expected=r.expected,
                    rendered_prompt=r.rendered_prompt,
                    output=r.output,
                    error=r.error,
                    latency_ms=r.latency_ms,
                    input_tokens=r.input_tokens,
                    output_tokens=r.output_tokens,
                    cost_usd=r.cost_usd,
                    judge_cost_usd=r.judge_cost_usd,
                    cached=bool(r.cached),
                    scores={k: Score.model_validate(v) for k, v in (r.scores or {}).items()},
                )
                for r in (results or [])
            ],
        )

    def get_run(self, run_id: str, *, with_results: bool = True) -> RunReport:
        with self.session() as s:
            row = s.get(RunRow, run_id)
            if row is None:
                raise NotFoundError(f"run {run_id!r} not found")
            return self._to_report(row, list(row.results) if with_results else None)

    def list_runs(
        self,
        suite_name: str | None = None,
        *,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
        branch: str | None = None,
        oldest_first: bool = False,
    ) -> list[RunReport]:
        stmt = select(RunRow)
        if suite_name:
            stmt = stmt.where(RunRow.suite_name == suite_name)
        if status:
            stmt = stmt.where(RunRow.status == status)
        if branch:
            stmt = stmt.where(RunRow.git_branch == branch)
        order = RunRow.created_at.asc() if oldest_first else RunRow.created_at.desc()
        stmt = stmt.order_by(order, RunRow.id).limit(limit).offset(offset)
        with self.session() as s:
            return [self._to_report(r, None) for r in s.scalars(stmt)]

    def latest_run(
        self, suite_name: str, *, exclude: str | None = None, branch: str | None = None
    ) -> RunReport | None:
        stmt = select(RunRow).where(RunRow.suite_name == suite_name, RunRow.status == "completed")
        if exclude:
            stmt = stmt.where(RunRow.id != exclude)
        if branch:
            stmt = stmt.where(RunRow.git_branch == branch)
        stmt = stmt.order_by(RunRow.created_at.desc()).limit(1)
        with self.session() as s:
            row = s.scalars(stmt).first()
            return self._to_report(row, list(row.results)) if row else None

    def suites(self) -> list[dict[str, Any]]:
        with self.session() as s:
            stmt = (
                select(
                    RunRow.suite_name,
                    func.count(RunRow.id),
                    func.max(RunRow.created_at),
                )
                .group_by(RunRow.suite_name)
                .order_by(RunRow.suite_name)
            )
            out = []
            for name, count, last in s.execute(stmt):
                latest = s.scalars(
                    select(RunRow)
                    .where(RunRow.suite_name == name, RunRow.status == "completed")
                    .order_by(RunRow.created_at.desc())
                    .limit(1)
                ).first()
                out.append(
                    {
                        "name": name,
                        "run_count": count,
                        "last_run_at": _aware(last),
                        "latest_run_id": latest.id if latest else None,
                        "latest_overall": latest.overall if latest else None,
                        "latest_pass_rate": latest.pass_rate if latest else None,
                    }
                )
            return out
