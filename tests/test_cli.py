from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_eval.cli import app
from llm_eval.config import get_settings
from llm_eval.storage import Repository

from .conftest import EXAMPLES

cli = CliRunner()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LLM_EVAL_DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    monkeypatch.setenv("GITHUB_SHA", "deadbeef")
    monkeypatch.setenv("GITHUB_REF_NAME", "main")
    monkeypatch.delenv("GITHUB_HEAD_REF", raising=False)
    monkeypatch.setenv("COLUMNS", "200")
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


TRIAGE = str(EXAMPLES / "ticket-triage.yaml")


def invoke(*args: str):
    return cli.invoke(app, list(args), catch_exceptions=False)


def test_validate(env):
    res = invoke("validate", TRIAGE)
    assert res.exit_code == 0
    assert "12 cases x 1 prompts x 2 models = 24 calls" in res.output


def test_validate_reports_errors(env: Path):
    bad = env / "bad.yaml"
    bad.write_text("name: x\n")
    res = invoke("validate", str(bad))
    assert res.exit_code == 2
    assert "invalid suite" in res.output


def test_run_store_and_gate(env: Path, monkeypatch: pytest.MonkeyPatch):
    summary = env / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    first = invoke("run", TRIAGE, "-m", "baseline", "--fail-on-regression", "--label", "base")
    assert first.exit_code == 0, first.output
    assert "no baseline to compare against" in first.output

    same = invoke("run", TRIAGE, "-m", "baseline", "--fail-on-regression")
    assert same.exit_code == 0, same.output
    assert "no regressions" in same.output

    # candidate vs baseline: different single cells get paired, and the gate trips
    worse = invoke(
        "run", TRIAGE, "-m", "candidate", "--fail-on-regression", "--markdown", str(env / "r.md")
    )
    assert worse.exit_code == 1
    assert "regressed" in worse.output
    md = (env / "r.md").read_text()
    assert "❌ regression detected" in md
    assert "regression detected" in summary.read_text()

    # without the flag the command reports but exits 0
    assert invoke("run", TRIAGE, "-m", "candidate", "--baseline", "none").exit_code == 0

    repo = Repository(f"sqlite:///{env / 'cli.db'}")
    runs = repo.list_runs("ticket-triage")
    assert len(runs) == 4
    assert {r.git_sha for r in runs} == {"deadbeef"}
    assert runs[-1].label == "base"


def test_max_drop_override(env: Path):
    invoke("run", TRIAGE, "-m", "baseline")
    res = invoke("run", TRIAGE, "-m", "candidate", "--max-drop", "0.3", "--fail-on-regression")
    # label drops 25 pts (< 30) but stays above its 0.7 floor
    assert res.exit_code == 0, res.output


def test_min_score_floor_gates_first_run(env: Path):
    suite = env / "floor.yaml"
    text = (EXAMPLES / "ticket-triage.yaml").read_text().replace("label: 0.7", "label: 0.9")
    suite.write_text(
        text.replace("../data/tickets.jsonl", str(EXAMPLES.parent / "data" / "tickets.jsonl"))
    )
    res = invoke(
        "run",
        str(suite),
        "-m",
        "candidate",
        "--no-store",
        "--baseline",
        "none",
        "--fail-on-regression",
    )
    assert res.exit_code == 1
    assert "below the floor" in res.output


def test_output_export_and_compare_files(env: Path):
    a, b = env / "a.json", env / "b.json"
    assert (
        invoke(
            "run", TRIAGE, "-m", "baseline", "-o", str(a), "--no-store", "--baseline", "none"
        ).exit_code
        == 0
    )
    assert (
        invoke(
            "run", TRIAGE, "-m", "candidate", "-o", str(b), "--no-store", "--baseline", "none"
        ).exit_code
        == 0
    )
    data = json.loads(a.read_text())
    assert data["suite_name"] == "ticket-triage"
    assert len(data["results"]) == 12

    ok = invoke("compare", str(a), str(a), "--fail-on-regression")
    assert ok.exit_code == 0
    bad = invoke("compare", str(a), str(b), "--fail-on-regression")
    assert bad.exit_code == 1
    as_json = invoke("compare", str(a), str(b), "--json")
    assert json.loads(as_json.output)["counts"]["regressed_cases"] == 3

    # a committed baseline file works as --baseline (no database needed)
    res = invoke(
        "run", TRIAGE, "-m", "candidate", "--no-store", "--baseline", str(a), "--fail-on-regression"
    )
    assert res.exit_code == 1


def test_runs_export_and_compare_ids(env: Path):
    invoke("run", TRIAGE, "-m", "baseline")
    invoke("run", TRIAGE, "-m", "candidate", "--baseline", "none")
    repo = Repository(f"sqlite:///{env / 'cli.db'}")
    new, old = (r.id for r in repo.list_runs())
    listing = invoke("runs")
    assert old in listing.output
    assert new in listing.output
    out = env / "exp.json"
    assert invoke("export", old, "-o", str(out)).exit_code == 0
    assert json.loads(out.read_text())["id"] == old
    assert invoke("compare", old, new).exit_code == 0
    assert invoke("export", "nope", "-o", str(out)).exit_code == 2
    assert invoke("compare", "nope", new).exit_code == 2


def test_missing_baseline_file(env: Path):
    res = invoke("run", TRIAGE, "-m", "baseline", "--baseline", str(env / "missing.json"))
    assert res.exit_code == 2
    assert "baseline file not found" in res.output


def test_unknown_model_is_a_usage_error(env: Path):
    res = invoke("run", TRIAGE, "-m", "gpt")
    assert res.exit_code == 2
    assert "unknown model" in res.output


def test_schema_command(env: Path):
    res = invoke("schema")
    assert '"Suite"' in res.output or '"title": "Suite"' in res.output


def test_example_suites_copyable(tmp_path: Path):
    # suites with relative dataset paths still load after copying the examples tree
    dest = tmp_path / "examples"
    shutil.copytree(EXAMPLES.parent, dest)
    res = cli.invoke(app, ["validate", str(dest / "suites" / "ticket-triage.yaml")])
    assert res.exit_code == 0
