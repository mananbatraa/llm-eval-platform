from __future__ import annotations

import asyncio

import httpx2
import pytest

from llm_eval.errors import ProviderError
from llm_eval.providers import Completion, CompletionRequest
from llm_eval.results import Score
from llm_eval.runner import Runner
from llm_eval.scorers import ScoreContext
from llm_eval.suite import load_suite, parse_suite

from .conftest import EXAMPLES, message_json


def suite(**kw):
    data = {
        "name": "t",
        "dataset": {
            "cases": [{"id": f"c{i}", "vars": {"q": str(i)}, "expected": str(i)} for i in range(5)]
        },
        "prompts": [
            {"id": "p1", "template": "{{q}}"},
            {"id": "p2", "template": "Q={{q}}", "system": "sys {{q}}"},
        ],
        "models": [
            {"id": "good", "provider": "mock"},
            {"id": "echo", "provider": "mock", "mode": "echo"},
        ],
        "scorers": [{"type": "exact_match"}],
    }
    data.update(kw)
    return parse_suite(data)


async def test_runs_full_matrix_and_summarises():
    report = await Runner(suite()).run(label="x", git_sha="abc", git_branch="main")
    assert len(report.results) == 2 * 2 * 5
    cells = report.summary.cells
    assert set(cells) == {"p1/good", "p1/echo", "p2/good", "p2/echo"}
    assert cells["p1/good"].scorers["exact_match"].mean == 1.0
    assert cells["p1/echo"].scorers["exact_match"].mean == 1.0  # echo of "{{q}}" == expected
    assert cells["p2/echo"].scorers["exact_match"].mean == 0.0
    assert report.summary.overall == pytest.approx(0.75)
    assert report.label == "x"
    assert report.git_branch == "main"
    assert report.suite_hash == suite().config_hash()
    assert report.id
    assert report.weights == {"exact_match": 1.0}


async def test_progress_callback_counts_every_cell():
    seen = []
    await Runner(suite()).run(on_result=lambda done, total, r: seen.append((done, total)))
    assert [d for d, _ in seen] == list(range(1, 21))
    assert {t for _, t in seen} == {20}


class FlakyProvider:
    def __init__(self, fail_on: set[str], exc: Exception):
        self.fail_on, self.exc = fail_on, exc

    async def complete(self, request: CompletionRequest) -> Completion:
        if request.case_id in self.fail_on:
            raise self.exc
        return Completion(text=str(request.expected), model="flaky", latency_ms=1.0)


@pytest.mark.parametrize(
    ("exc", "message"),
    [
        (ProviderError("model refused"), "model refused"),
        (RuntimeError("kaboom"), "RuntimeError: kaboom"),
    ],
)
async def test_model_errors_become_failed_results(exc, message):
    s = suite(models=[{"id": "good", "provider": "mock"}])
    runner = Runner(s, providers={"good": FlakyProvider({"c1"}, exc)})
    report = await runner.run()
    bad = [r for r in report.results if r.case_id == "c1"]
    assert all(r.error == message and not r.passed for r in bad)
    assert all(r.scores["exact_match"].value == 0 for r in bad)
    assert report.summary.n_errors == 2
    assert report.summary.cells["p1/good"].n_errors == 1


class SlowProvider:
    async def complete(self, request: CompletionRequest) -> Completion:
        await asyncio.sleep(5)
        raise AssertionError("unreachable")


async def test_model_timeout():
    s = suite(models=[{"id": "good", "provider": "mock"}])
    report = await Runner(s, providers={"good": SlowProvider()}, timeout_s=0.05).run()
    assert all(r.error and "timed out" in r.error for r in report.results)


class BrokenScorer:
    key, weight = "broken", 1.0

    async def score(self, ctx: ScoreContext) -> Score:
        raise ValueError("bad scorer")


class HangingScorer:
    key, weight = "hang", 1.0

    async def score(self, ctx: ScoreContext) -> Score:
        await asyncio.sleep(5)
        raise AssertionError


async def test_scorer_failures_are_isolated():
    s = suite(models=[{"id": "good", "provider": "mock"}])
    report = await Runner(s, scorers=[BrokenScorer(), HangingScorer()], timeout_s=0.05).run()
    r = report.results[0]
    assert r.output == "0"
    assert r.scores["broken"].reason == "scorer error: ValueError: bad scorer"
    assert r.scores["hang"].reason == "scorer timed out"
    assert r.scores["broken"].details == {"error": True}


async def test_concurrency_limit_is_respected():
    active = peak = 0

    class Counting:
        async def complete(self, request: CompletionRequest) -> Completion:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return Completion(text="x", model="c", latency_ms=1)

    s = suite(models=[{"id": "good", "provider": "mock"}])
    await Runner(s, providers={"good": Counting()}, concurrency=3).run()
    assert peak == 3


async def test_system_prompt_is_rendered():
    seen = []

    class Recording:
        async def complete(self, request: CompletionRequest) -> Completion:
            seen.append(request.system)
            return Completion(text="", model="r", latency_ms=0)

    s = suite(
        models=[{"id": "good", "provider": "mock"}],
        prompts=[{"id": "p", "template": "x", "system": "sys {{q}}"}],
    )
    await Runner(s, providers={"good": Recording()}).run()
    assert sorted(seen) == [f"sys {i}" for i in range(5)]


async def test_example_suites_run_offline():
    triage = await Runner(load_suite(EXAMPLES / "ticket-triage.yaml")).run()
    cells = triage.summary.cells
    assert cells["v1/baseline"].pass_rate == 1.0
    assert cells["v1/candidate"].scorers["label"].mean == pytest.approx(0.75)
    invoice = await Runner(load_suite(EXAMPLES / "invoice-extraction.yaml")).run()
    assert invoice.summary.cells["json-v1/mock-good"].pass_rate == 1.0
    fenced = invoice.summary.cells["json-v1/mock-fenced"]
    assert fenced.scorers["schema"].mean == pytest.approx(1 / 3)


async def test_live_suite_with_mocked_claude(fake_anthropic):
    """claude-qa wires a Claude model and a Claude judge; both go through the SDK client."""

    def handler(body, request):
        if "output_config" in body and "format" in body["output_config"]:
            return httpx2.Response(200, json=message_json('{"reasoning": "fine", "score": 5}'))
        return httpx2.Response(
            200, json=message_json("The server cannot find the requested resource.")
        )

    fake = fake_anthropic(handler)
    report = await Runner(load_suite(EXAMPLES / "claude-qa.yaml"), client_factory=fake.client).run()
    assert report.summary.n_errors == 0
    assert report.summary.cells["terse/opus"].scorers["judge"].mean == 1.0
    assert len(fake.requests) == 16  # 8 completions + 8 judgements
    assert report.weights == {"similarity": 1.0, "judge": 2.0}
