from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest

from llm_eval.errors import NotFoundError
from llm_eval.storage import Repository

from .conftest import make_report, make_result

T0 = datetime(2026, 12, 1, tzinfo=UTC)


def report(run_id, values, minutes=0, **kw):
    return make_report(
        run_id,
        [make_result(f"c{i}", {"acc": v}) for i, v in enumerate(values)],
        created_at=T0 + timedelta(minutes=minutes),
        **kw,
    )


def check_roundtrip(repo: Repository):
    r = report("r1", [1, 0.5, 0], branch="main")
    r.results[0].vars = {"q": "hi", "nested": {"a": [1, 2]}}
    r.results[0].expected = {"total": 3}
    repo.save_report(r)
    got = repo.get_run("r1")
    assert got.model_dump() == r.model_dump()
    assert got.created_at.tzinfo is not None
    assert repo.get_run("r1", with_results=False).results == []


def test_roundtrip_sqlite(repo):
    check_roundtrip(repo)


@pytest.mark.postgres
@pytest.mark.skipif(not os.environ.get("LLM_EVAL_TEST_POSTGRES_URL"), reason="no Postgres")
def test_roundtrip_postgres():
    repo = Repository(os.environ["LLM_EVAL_TEST_POSTGRES_URL"])
    repo.create_schema()
    for run in repo.list_runs(limit=1000):
        repo.delete_run(run.id)
    check_roundtrip(repo)
    repo.save_report(report("r2", [1], minutes=5, suite="other"))
    assert [s["name"] for s in repo.suites()] == ["other", "s"]
    repo.delete_run("r1")
    repo.delete_run("r2")


def test_start_then_complete(repo):
    repo.start_run("r1", "s", "h", label="nightly", git_sha="abc", git_branch="feat")
    started = repo.get_run("r1")
    assert started.status == "running"
    assert started.summary.cells == {}
    final = report("r1", [1, 1])
    repo.save_report(final)
    got = repo.get_run("r1")
    assert got.status == "completed"
    assert got.label == "nightly"  # kept from start_run
    assert got.git_branch == "feat"
    assert len(got.results) == 2
    repo.save_report(final)  # idempotent re-save replaces results
    assert len(repo.get_run("r1").results) == 2


def test_fail_and_delete(repo):
    repo.start_run("r1", "s", "h")
    repo.fail_run("r1", "boom")
    got = repo.get_run("r1")
    assert (got.status, got.error) == ("failed", "boom")
    assert got.finished_at is not None
    repo.delete_run("r1")
    with pytest.raises(NotFoundError):
        repo.get_run("r1")
    with pytest.raises(NotFoundError):
        repo.delete_run("r1")
    with pytest.raises(NotFoundError):
        repo.fail_run("r1", "x")


def test_listing_latest_and_suites(repo):
    repo.save_report(report("a", [1], minutes=0, branch="main"))
    repo.save_report(report("b", [0], minutes=1, branch="feat"))
    repo.save_report(report("c", [1], minutes=2, branch="main", suite="other"))
    repo.start_run("d", "s", "h")  # running runs are never baselines

    assert [r.id for r in repo.list_runs("s")] == ["d", "b", "a"]
    assert [r.id for r in repo.list_runs("s", oldest_first=True, status="completed")] == ["a", "b"]
    assert [r.id for r in repo.list_runs(limit=1, offset=1)] == ["c"]
    assert [r.id for r in repo.list_runs(branch="main")] == ["c", "a"]

    assert repo.latest_run("s").id == "b"
    assert repo.latest_run("s", exclude="b").id == "a"
    assert repo.latest_run("s", branch="main").id == "a"
    assert repo.latest_run("missing") is None
    assert len(repo.latest_run("s").results) == 1

    suites = {s["name"]: s for s in repo.suites()}
    assert suites["s"]["run_count"] == 3
    assert suites["s"]["latest_run_id"] == "b"
    assert suites["s"]["latest_overall"] == 0
    assert suites["other"]["latest_pass_rate"] == 1


def test_in_memory_sqlite():
    repo = Repository("sqlite:///:memory:")
    repo.create_schema()
    repo.save_report(report("m", [1]))
    assert repo.get_run("m").summary.overall == 1
