"""Cost tracking (prices, per-result and per-run spend, budgets) and the response cache."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import httpx2
import pytest
from sqlalchemy import inspect, text

from llm_eval.pricing import BUILTIN_PRICES, Price, cost_usd, lookup_price
from llm_eval.providers import Completion, CompletionRequest
from llm_eval.regression import compare
from llm_eval.report import comparison_markdown, run_markdown, usd
from llm_eval.results import summarize
from llm_eval.runner import Runner
from llm_eval.storage import Repository, SqlCompletionCache, cache_key
from llm_eval.suite import Thresholds, load_suite, parse_suite

from .conftest import EXAMPLES, make_report, make_result, message_json

OPUS = BUILTIN_PRICES["claude-opus-5-5"]


# --------------------------------------------------------------------------- pricing


def test_lookup_price_table_snapshot_override_and_unknown():
    assert lookup_price("claude-opus-5-5") == Price(input_per_mtok=4, output_per_mtok=20)
    assert lookup_price("claude-sonnet-4-6-20260115") == BUILTIN_PRICES["claude-sonnet-4-6"]
    custom = Price(input_per_mtok=1, output_per_mtok=2)
    assert lookup_price("claude-opus-5-5", custom) is custom
    assert lookup_price("mock:x") is None
    assert lookup_price("claude-opus-5-5-preview") is None


def test_cost_math_and_unknowns():
    assert OPUS.cost(1_000_000, 0) == pytest.approx(4.0)
    assert cost_usd(OPUS, 1000, 500) == pytest.approx((1000 * 4 + 500 * 20) / 1e6)
    assert cost_usd(None, 10, 10) is None
    assert cost_usd(OPUS, None, None) is None
    assert cost_usd(OPUS, 10, None) == pytest.approx(40 / 1e6)


def test_usd_formatting():
    assert usd(None) == "-"
    assert usd(0) == "$0"
    assert usd(0.00123) == "$0.0012"
    assert usd(0.000029) == "<$0.0001"
    assert usd(1234.5) == "$1,234.50"


# --------------------------------------------------------------------------- summaries


def priced(case_id: str, cost: float | None, *, cached: bool = False, judge: float | None = None):
    r = make_result(case_id, {"acc": 1.0})
    r.cost_usd, r.cached, r.judge_cost_usd = cost, cached, judge
    return r


def test_summary_spend_excludes_cached_outputs_and_reports_savings():
    s = summarize(
        [priced("a", 0.01), priced("b", 0.02, cached=True), priced("c", 0.03, judge=0.005)]
    )
    cell = s.cells["p/m"]
    assert cell.cost_usd == pytest.approx(0.04)
    assert cell.saved_usd == pytest.approx(0.02)
    assert cell.judge_cost_usd == pytest.approx(0.005)
    assert cell.n_cached == 1
    assert s.cost_usd == pytest.approx(0.045)
    assert s.saved_usd == pytest.approx(0.02)
    assert s.n_cached == 1


def test_summary_cost_unknown_is_not_zero_and_all_cached_is_zero():
    unknown = summarize([priced("a", None), priced("b", None)])
    assert unknown.cost_usd is None
    assert unknown.cells["p/m"].cost_usd is None
    all_cached = summarize([priced("a", 0.01, cached=True)])
    assert all_cached.cost_usd == 0
    assert all_cached.saved_usd == pytest.approx(0.01)


# --------------------------------------------------------------------------- runner costs


def mock_suite(**model):
    return parse_suite(
        {
            "name": "costs",
            "dataset": {"cases": [{"id": "c1", "vars": {"q": "one two three"}, "expected": "a b"}]},
            "prompts": [{"id": "p", "template": "{{q}}"}],
            "models": [{"id": "m", "provider": "mock", **model}],
            "scorers": [{"type": "exact_match"}],
        }
    )


async def test_mock_model_with_pricing_reports_cost():
    report = await Runner(
        mock_suite(pricing={"input_per_mtok": 1_000_000, "output_per_mtok": 2_000_000})
    ).run()
    r = report.results[0]
    assert (r.input_tokens, r.output_tokens) == (3, 2)
    assert r.cost_usd == pytest.approx(3 + 4)
    assert report.summary.cost_usd == pytest.approx(7)


async def test_unpriced_model_has_unknown_cost():
    report = await Runner(mock_suite()).run()
    assert report.results[0].cost_usd is None
    assert report.summary.cost_usd is None


def test_pricing_does_not_change_config_hash():
    plain = mock_suite().config_hash()
    assert mock_suite(pricing={"input_per_mtok": 9, "output_per_mtok": 9}).config_hash() == plain
    budget = mock_suite().model_copy(update={"thresholds": Thresholds(max_cost_usd=1.0)})
    assert budget.config_hash() != plain


def claude_handler(body, request):
    if "format" in body.get("output_config", {}):
        return httpx2.Response(
            200, json=message_json('{"reasoning": "ok", "score": 5}', usage=(100, 20))
        )
    return httpx2.Response(200, json=message_json("Not Found.", usage=(30, 10)))


async def test_claude_and_judge_costs_come_from_reported_usage(fake_anthropic):
    fake = fake_anthropic(claude_handler)
    suite = load_suite(EXAMPLES / "claude-qa.yaml").select(prompts=["terse"])
    report = await Runner(suite, client_factory=fake.client).run()
    r = report.results[0]
    assert r.cost_usd == pytest.approx(OPUS.cost(30, 10))
    assert r.judge_cost_usd == pytest.approx(OPUS.cost(100, 20))
    assert r.scores["judge"].details["input_tokens"] == 100
    n = len(report.results)
    assert report.summary.cost_usd == pytest.approx(n * (OPUS.cost(30, 10) + OPUS.cost(100, 20)))


async def test_fallback_model_is_priced_as_the_model_that_answered(fake_anthropic):
    def handler(body, request):
        return httpx2.Response(
            200, json=message_json("x", model="claude-opus-4-8", usage=(1000, 1000))
        )

    suite = parse_suite(
        {
            "name": "fb",
            "dataset": {"cases": [{"id": "c", "vars": {}, "expected": "x"}]},
            "prompts": [{"id": "p", "template": "hi"}],
            "models": [{"id": "m", "provider": "anthropic", "model": "claude-opus-5-5"}],
            "scorers": [{"type": "exact_match"}],
        }
    )
    report = await Runner(suite, client_factory=fake_anthropic(handler).client).run()
    assert report.results[0].cost_usd == pytest.approx(
        BUILTIN_PRICES["claude-opus-4-8"].cost(1000, 1000)
    )


# --------------------------------------------------------------------------- budget gate


def test_budget_gate_fails_only_when_known_cost_exceeds_it():
    head = make_report("h", [priced("a", 0.5), priced("b", 0.7)])
    over = compare(None, head, Thresholds(max_cost_usd=1.0))
    assert not over.passed
    assert over.over_budget
    assert "exceeds the budget $1.0000" in over.reasons[0]
    assert compare(None, head, Thresholds(max_cost_usd=2.0)).passed
    unknown = make_report("u", [priced("a", None)])
    assert compare(None, unknown, Thresholds(max_cost_usd=0.0)).passed


def test_markdown_shows_costs_and_cache_savings():
    base = make_report("b", [priced("a", 0.02)])
    head = make_report("h", [priced("a", 0.02, cached=True)])
    md = run_markdown(head)
    assert "Estimated cost **$0**; 1 output(s) replayed from cache (saved $0.0200)" in md
    assert "| cost |" in md
    assert "Cost: $0.0200 -> $0." in comparison_markdown(compare(base, head))


# --------------------------------------------------------------------------- response cache


def test_cache_key_covers_identity_system_and_prompt():
    ident = {"provider": "anthropic", "model": "a", "effort": "low"}
    k = cache_key(ident, system="s", prompt="p")
    assert k == cache_key(dict(reversed(ident.items())), system="s", prompt="p")
    assert k != cache_key({**ident, "effort": "high"}, system="s", prompt="p")
    assert k != cache_key(ident, system=None, prompt="p")
    assert k != cache_key(ident, system="s", prompt="p ")


def test_sql_cache_roundtrip_stats_and_clear(repo: Repository):
    cache = SqlCompletionCache(repo)
    assert cache.get("k") is None
    done = Completion(text="hi", model="m", latency_ms=5.0, input_tokens=1, output_tokens=2)
    cache.put("k", done)
    cache.put("k", done)  # upsert, not a duplicate-key error
    assert cache.get("k") == Completion(
        text="hi", model="m", latency_ms=5.0, input_tokens=1, output_tokens=2
    )
    cache.get("k")
    st = cache.stats()
    assert (st.entries, st.hits) == (1, 2)
    assert st.oldest is not None
    assert st.oldest.tzinfo is not None
    assert cache.clear(older_than=timedelta(days=1)) == 0
    assert cache.clear() == 1
    assert cache.stats().entries == 0


async def test_cached_rerun_makes_no_model_calls(fake_anthropic, repo: Repository):
    fake = fake_anthropic(claude_handler)
    suite = load_suite(EXAMPLES / "claude-qa.yaml")
    cache = SqlCompletionCache(repo)
    first = await Runner(suite, client_factory=fake.client, cache=cache, cache_mode="use").run()
    completions = [b for b in fake.requests if "format" not in b.get("output_config", {})]
    assert len(completions) == 8
    assert not any(r.cached for r in first.results)

    fake.requests.clear()
    second = await Runner(suite, client_factory=fake.client, cache=cache, cache_mode="use").run()
    assert all(r.cached for r in second.results)
    # Only the judge runs again: model outputs are replayed.
    assert all("format" in b["output_config"] for b in fake.requests)
    assert [r.output for r in second.results] == [r.output for r in first.results]
    cell = second.summary.cells["terse/opus"]
    assert cell.cost_usd == 0
    assert cell.saved_usd == pytest.approx(4 * OPUS.cost(30, 10))
    assert second.summary.n_cached == 8


async def test_refresh_mode_calls_again_and_off_mode_ignores_cache(fake_anthropic, repo):
    fake = fake_anthropic(claude_handler)
    suite = load_suite(EXAMPLES / "claude-qa.yaml").select(prompts=["terse"])
    cache = SqlCompletionCache(repo)
    await Runner(suite, client_factory=fake.client, cache=cache, cache_mode="use").run()
    for mode in ("refresh", "off"):
        fake.requests.clear()
        report = await Runner(suite, client_factory=fake.client, cache=cache, cache_mode=mode).run()
        assert not any(r.cached for r in report.results)
        assert sum("format" not in b.get("output_config", {}) for b in fake.requests) == 4


async def test_changed_effort_misses_the_cache(fake_anthropic, repo):
    fake = fake_anthropic(claude_handler)
    suite = load_suite(EXAMPLES / "claude-qa.yaml").select(prompts=["terse"])
    cache = SqlCompletionCache(repo)
    await Runner(suite, client_factory=fake.client, cache=cache, cache_mode="use").run()
    model = suite.models[0].model_copy(update={"effort": "high"})
    changed = suite.model_copy(update={"models": [model]})
    report = await Runner(changed, client_factory=fake.client, cache=cache, cache_mode="use").run()
    assert not any(r.cached for r in report.results)


async def test_mock_models_are_never_cached(repo):
    cache = SqlCompletionCache(repo)
    for _ in range(2):
        report = await Runner(mock_suite(), cache=cache, cache_mode="use").run()
        assert not report.results[0].cached
    assert cache.stats().entries == 0


class BrokenCache:
    def get(self, key: str) -> Completion | None:
        raise RuntimeError("db down")

    def put(self, key: str, completion: Completion) -> None:
        raise RuntimeError("db down")


class CacheableEcho:
    def __init__(self) -> None:
        self.calls = 0

    def cache_identity(self) -> dict[str, str]:
        return {"provider": "echo"}

    async def complete(self, request: CompletionRequest) -> Completion:
        self.calls += 1
        return Completion(text=str(request.expected), model="echo", latency_ms=1.0)


async def test_broken_cache_degrades_to_live_calls():
    provider = CacheableEcho()
    report = await Runner(
        mock_suite(), providers={"m": provider}, cache=BrokenCache(), cache_mode="use"
    ).run()
    assert report.summary.n_errors == 0
    assert provider.calls == 1


# --------------------------------------------------------------------------- storage


def test_costs_and_cache_flags_roundtrip(repo: Repository):
    rep = make_report("r", [priced("a", 0.01, cached=True, judge=0.002), priced("b", None)])
    repo.save_report(rep)
    got = repo.get_run("r")
    assert got.model_dump() == rep.model_dump()


def test_create_schema_adds_columns_to_an_older_database(tmp_path: Path):
    url = f"sqlite:///{tmp_path / 'old.db'}"
    old = Repository(url)
    old.create_schema()
    with old.engine.begin() as conn:
        for col in ("cost_usd", "judge_cost_usd", "cached"):
            conn.execute(text(f"ALTER TABLE results DROP COLUMN {col}"))
    assert "cost_usd" not in {c["name"] for c in inspect(old.engine).get_columns("results")}

    upgraded = Repository(url)
    upgraded.create_schema()
    cols = {c["name"] for c in inspect(upgraded.engine).get_columns("results")}
    assert {"cost_usd", "judge_cost_usd", "cached"} <= cols
    upgraded.save_report(make_report("r", [priced("a", 0.5)]))
    assert upgraded.get_run("r").results[0].cost_usd == 0.5


@pytest.mark.postgres
@pytest.mark.skipif(not os.environ.get("LLM_EVAL_TEST_POSTGRES_URL"), reason="no Postgres")
def test_cache_and_column_upgrade_on_postgres():
    repo = Repository(os.environ["LLM_EVAL_TEST_POSTGRES_URL"])
    repo.create_schema()
    with repo.engine.begin() as conn:
        conn.execute(text("ALTER TABLE results DROP COLUMN IF EXISTS judge_cost_usd"))
    repo.create_schema()
    assert "judge_cost_usd" in {c["name"] for c in inspect(repo.engine).get_columns("results")}

    cache = SqlCompletionCache(repo)
    cache.clear()
    cache.put("pg", Completion(text="x", model="m", latency_ms=1.0, output_tokens=3))
    cache.put("pg", Completion(text="y", model="m", latency_ms=1.0, output_tokens=3))
    hit = cache.get("pg")
    assert hit is not None
    assert hit.text == "y"
    assert cache.stats().hits == 1
    assert cache.clear() == 1
