from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llm_eval.api import create_app
from llm_eval.config import Settings
from llm_eval.storage import Repository

from .conftest import EXAMPLES, make_report, make_result


@pytest.fixture
def setup(tmp_path: Path):
    repo = Repository(f"sqlite:///{tmp_path / 'api.db'}")
    settings = Settings(database_url="sqlite://", suites_dir=EXAMPLES)
    app = create_app(settings, repo=repo)
    with TestClient(app) as client:
        yield client, repo, app


def wait_for(app, timeout=5.0):
    async def _wait():
        tasks = list(app.state.tasks)
        if tasks:
            await asyncio.wait_for(asyncio.gather(*tasks), timeout)

    return _wait()


def seed(repo):
    repo.save_report(
        make_report("a", [make_result(f"c{i}", {"acc": 1}) for i in range(4)], suite="demo")
    )
    repo.save_report(
        make_report(
            "b",
            [
                make_result(f"c{i}", {"acc": v}, output=f"answer {i}")
                for i, v in enumerate([1, 1, 0, 0])
            ],
            suite="demo",
        )
    )


def test_health(setup):
    client, _, _ = setup
    assert client.get("/api/health").json()["status"] == "ok"


def test_runs_results_compare_trend(setup):
    client, repo, _ = setup
    seed(repo)

    runs = client.get("/api/runs", params={"suite": "demo"}).json()
    assert [r["id"] for r in runs] == ["b", "a"]
    assert "results" not in runs[0]

    run = client.get("/api/runs/b").json()
    assert run["summary"]["cells"]["p/m"]["scorers"]["acc"]["mean"] == 0.5

    page = client.get("/api/runs/b/results", params={"outcome": "failed"}).json()
    assert page["total"] == 2
    assert {i["case_id"] for i in page["items"]} == {"c2", "c3"}
    assert page["items"][0]["passed_all"] is False
    assert (
        client.get("/api/runs/b/results", params={"outcome": "passed", "limit": 1}).json()["total"]
        == 2
    )
    assert client.get("/api/runs/b/results", params={"q": "answer 3"}).json()["total"] == 1
    assert client.get("/api/runs/b/results", params={"cell": "x/y"}).json()["total"] == 0
    assert client.get("/api/runs/b/results", params={"outcome": "error"}).json()["total"] == 0

    cmp = client.get("/api/compare", params={"base": "a", "head": "b"}).json()
    assert cmp["passed"] is False
    assert cmp["counts"]["regressed_cases"] == 2
    assert cmp["scorers"][0]["delta"] == -0.5
    assert client.get("/api/compare", params={"base": "a", "head": "b", "max_drop": 0.6}).json()[
        "passed"
    ]

    trend = client.get("/api/suites/demo/trend").json()
    assert [p["run_id"] for p in trend] == ["a", "b"]  # oldest first
    assert trend[1]["cells"]["p/m"]["scorers"]["acc"]["mean"] == 0.5

    suites = client.get("/api/suites").json()
    assert suites[0]["name"] == "demo"
    assert suites[0]["run_count"] == 2


def test_not_found_and_validation(setup):
    client, _, _ = setup
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/runs/nope/results").status_code == 404
    assert client.get("/api/compare", params={"base": "x", "head": "y"}).status_code == 404
    assert client.get("/api/suites/nope/trend").status_code == 404
    assert client.get("/api/runs", params={"limit": 0}).status_code == 422
    assert client.delete("/api/runs/nope").status_code == 404


def test_delete_run(setup):
    client, repo, _ = setup
    seed(repo)
    assert client.delete("/api/runs/a").status_code == 204
    assert client.get("/api/runs/a").status_code == 404


def test_suite_files(setup):
    client, _, _ = setup
    files = {f["file"]: f for f in client.get("/api/suite-files").json()}
    assert files["ticket-triage.yaml"]["valid"]
    assert files["ticket-triage.yaml"]["models"] == ["baseline", "candidate"]
    assert files["ticket-triage.yaml"]["n_cases"] == 12


def test_suite_files_reports_invalid(tmp_path: Path):
    (tmp_path / "bad.yaml").write_text("name: nope\n")
    app = create_app(Settings(database_url="sqlite://", suites_dir=tmp_path))
    with TestClient(app) as client:
        files = client.get("/api/suite-files").json()
    assert files[0]["valid"] is False
    assert "invalid suite" in files[0]["error"]


def test_start_run_in_background(setup):
    client, repo, app = setup
    res = client.post(
        "/api/runs",
        json={"suite_file": "ticket-triage.yaml", "models": ["candidate"], "label": "ui"},
    )
    assert res.status_code == 202
    run_id = res.json()["run_id"]
    client.portal.call(wait_for, app)
    run = client.get(f"/api/runs/{run_id}").json()
    assert run["status"] == "completed"
    assert run["label"] == "ui"
    assert list(run["summary"]["cells"]) == ["v1/candidate"]
    assert len(repo.get_run(run_id).results) == 12
    assert run["summary"]["cost_usd"] > 0  # the demo suite prices its mock models
    item = client.get(f"/api/runs/{run_id}/results", params={"limit": 1}).json()["items"][0]
    assert item["cost_usd"] > 0
    assert item["cached"] is False


def test_start_run_accepts_cache_mode(setup):
    client, _, app = setup
    body = {"suite_file": "ticket-triage.yaml", "models": ["baseline"], "cache": "use"}
    res = client.post("/api/runs", json=body)
    assert res.status_code == 202
    client.portal.call(wait_for, app)
    assert client.get(f"/api/runs/{res.json()['run_id']}").json()["status"] == "completed"
    bad = client.post("/api/runs", json={**body, "cache": "sometimes"})
    assert bad.status_code == 422


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"suite_file": "../../pyproject.toml"}, 400),
        ({"suite_file": "../suites/../../README.md"}, 400),
        ({"suite_file": "missing.yaml"}, 404),
        ({"suite_file": "ticket-triage.yaml", "models": ["nope"]}, 422),
        ({}, 422),
    ],
)
def test_start_run_rejects_bad_input(setup, body, status):
    client, _, _ = setup
    assert client.post("/api/runs", json=body).status_code == status


def test_failed_background_run_is_marked(setup, monkeypatch):
    client, _repo, app = setup

    async def boom(*args, **kwargs):
        raise RuntimeError("exploded")

    monkeypatch.setattr("llm_eval.runner.Runner.run", boom)
    run_id = client.post("/api/runs", json={"suite_file": "ticket-triage.yaml"}).json()["run_id"]
    client.portal.call(wait_for, app)
    run = client.get(f"/api/runs/{run_id}").json()
    assert run["status"] == "failed"
    assert "exploded" in run["error"]


def test_serves_dashboard_build(tmp_path: Path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>dashboard</html>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    (dist / "favicon.svg").write_text("<svg/>")
    app = create_app(Settings(database_url="sqlite://", web_dist=dist))
    with TestClient(app) as client:
        assert "dashboard" in client.get("/").text
        assert "dashboard" in client.get("/runs/abc").text  # SPA fallback
        assert client.get("/assets/app.js").text == "console.log(1)"
        assert client.get("/favicon.svg").text == "<svg/>"
        assert client.get("/api/nope").status_code == 404
        assert client.get("/api/health").status_code == 200


def test_start_run_with_repeats(setup):
    client, _, app = setup
    files = {f["file"]: f for f in client.get("/api/suite-files").json()}
    assert files["flaky-triage.yaml"]["repeats"] == 5
    assert files["ticket-triage.yaml"]["repeats"] == 1
    body = {"suite_file": "flaky-triage.yaml", "models": ["jittery"], "repeats": 2}
    res = client.post("/api/runs", json=body)
    assert res.status_code == 202
    client.portal.call(wait_for, app)
    run = client.get(f"/api/runs/{res.json()['run_id']}").json()
    cell = run["summary"]["cells"]["v1/jittery"]
    assert (cell["n_cases"], cell["repeats"], cell["n_samples"]) == (12, 2, 24)
    items = client.get(f"/api/runs/{run['id']}/results", params={"limit": 200}).json()["items"]
    assert sorted({i["repeat"] for i in items}) == [0, 1]
    flaky = set(cell["flaky_cases"])
    assert flaky  # the seeded noise makes at least one ticket flaky
    params = {"outcome": "flaky", "limit": 200}
    got = client.get(f"/api/runs/{run['id']}/results", params=params).json()["items"]
    assert {i["case_id"] for i in got} == flaky
    assert len(got) == 2 * len(flaky)
    assert client.post("/api/runs", json={**body, "repeats": 0}).status_code == 422
