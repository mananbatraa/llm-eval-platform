"""Repeated sampling (``repeats: N``): runner matrix, summaries, flakiness, cache keys and
the variance-aware (hierarchical bootstrap) regression gate."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from llm_eval.cli import app
from llm_eval.errors import SuiteError
from llm_eval.providers import CompletionRequest
from llm_eval.providers.mock import MockProvider
from llm_eval.regression import bootstrap_ci, compare, hierarchical_bootstrap_ci
from llm_eval.report import comparison_markdown, run_markdown
from llm_eval.results import summarize
from llm_eval.runner import Runner
from llm_eval.storage import Repository, SqlCompletionCache, cache_key
from llm_eval.suite import MockModelSpec, Thresholds, load_suite, parse_suite

from .conftest import EXAMPLES, make_report, make_result
from .test_cost_cache import claude_handler

FLAKY = EXAMPLES / "flaky-triage.yaml"


def suite(**kw):
    data = {
        "name": "t",
        "dataset": {"cases": [{"id": f"c{i}", "expected": str(i)} for i in range(4)]},
        "prompts": [{"id": "p", "template": "q"}],
        "models": [{"id": "m", "provider": "mock"}],
        "scorers": [{"type": "exact_match", "name": "acc"}],
    }
    data.update(kw)
    return parse_suite(data)


def repeated(run_id: str, per_case: list[list[float]], **kw):
    """A report whose case ``ci`` has one result per value in ``per_case[i]``."""
    rows = [
        make_result(f"c{i}", {"acc": v}, output=f"o{v}", repeat=k)
        for i, values in enumerate(per_case)
        for k, v in enumerate(values)
    ]
    return make_report(run_id, rows, **kw)


# --------------------------------------------------------------------------- suite


def test_repeats_validation_and_config_hash():
    assert suite().repeats == 1
    assert suite(repeats=3).repeats == 3
    for bad in (0, 51):
        with pytest.raises(SuiteError, match="repeats"):
            suite(repeats=bad)
    # One sample is the historical behaviour: the hash must not move for existing suites.
    assert suite().config_hash() == suite(repeats=1).config_hash()
    assert suite().config_hash() != suite(repeats=3).config_hash()
    assert suite().select(repeats=4).repeats == 4
    with pytest.raises(SuiteError, match="between 1 and 50"):
        suite().select(repeats=0)


def test_mock_noise_is_deterministic_and_rate_is_respected():
    spec = MockModelSpec(id="m", provider="mock", noise_rate=0.3, noise_seed=1)
    provider = MockProvider(spec)
    picks = [provider._noisy(CompletionRequest("c", "p", sample=k)) for k in range(2000)]
    assert picks == [provider._noisy(CompletionRequest("c", "p", sample=k)) for k in range(2000)]
    assert 0.25 < sum(picks) / len(picks) < 0.35
    quiet = MockProvider(MockModelSpec(id="m", provider="mock"))
    assert not any(quiet._noisy(CompletionRequest("c", "p", sample=k)) for k in range(50))


# --------------------------------------------------------------------------- runner + summary


async def test_runner_samples_every_case_n_times():
    report = await Runner(suite(repeats=3)).run()
    assert len(report.results) == 4 * 3
    assert sorted((r.case_id, r.repeat) for r in report.results) == [
        (f"c{i}", k) for i in range(4) for k in range(3)
    ]
    cell = report.summary.cells["p/m"]
    assert (cell.n_cases, cell.repeats, cell.n_samples) == (4, 3, 12)
    assert cell.pass_all_rate == 1.0
    assert cell.flaky_cases == []
    assert report.summary.repeats == 3


async def test_flaky_example_suite_reports_flaky_cases():
    report = await Runner(load_suite(FLAKY)).run()
    steady, jittery = report.summary.cells["v1/steady"], report.summary.cells["v1/jittery"]
    assert steady.flaky_cases == []
    assert steady.pass_all_rate == 1.0
    assert jittery.flaky_cases  # the seeded noise hits some tickets on some samples
    assert jittery.pass_all_rate is not None
    assert jittery.pass_all_rate < jittery.pass_rate
    assert report.summary.n_flaky == len(jittery.flaky_cases)
    # Deterministic: the same suite flags the same tickets every time.
    again = await Runner(load_suite(FLAKY)).run()
    assert again.summary.cells["v1/jittery"].flaky_cases == jittery.flaky_cases


def test_summary_without_repeats_keeps_single_sample_semantics():
    s = summarize([make_result("a", {"acc": 1}), make_result("b", {"acc": 0})])
    cell = s.cells["p/m"]
    assert (cell.n_cases, cell.repeats, cell.n_samples) == (2, 1, 2)
    assert cell.pass_all_rate is None
    assert cell.flaky_cases == []
    assert s.n_flaky == 0


def test_summary_flakiness_and_pass_all():
    report = repeated("r", [[1, 1, 1], [1, 0, 1], [0, 0, 0], [1, 1, 0]])
    cell = report.summary.cells["p/m"]
    assert cell.flaky_cases == ["c1", "c3"]
    assert cell.pass_all_rate == 0.25
    assert cell.pass_rate == pytest.approx(7 / 12)
    assert cell.scorers["acc"].mean == pytest.approx(7 / 12)


# --------------------------------------------------------------------------- storage + cache


def test_repeat_index_roundtrips_through_storage(repo: Repository):
    report = repeated("r1", [[1, 0], [1, 1]])
    repo.save_report(report)
    got = repo.get_run("r1")
    assert [r.repeat for r in got.results] == [0, 1, 0, 1]
    assert got.model_dump() == report.model_dump()


def test_cache_key_separates_samples_but_keeps_sample_zero_stable():
    ident = {"provider": "anthropic", "model": "x"}
    base = cache_key(ident, system=None, prompt="p")
    assert cache_key(ident, system=None, prompt="p", sample=0) == base
    assert cache_key(ident, system=None, prompt="p", sample=1) != base
    assert cache_key(ident, system=None, prompt="p", sample=1) != cache_key(
        ident, system=None, prompt="p", sample=2
    )


async def test_cached_rerun_replays_each_sample(fake_anthropic, repo: Repository):
    fake = fake_anthropic(claude_handler)
    qa = load_suite(EXAMPLES / "claude-qa.yaml").select(prompts=["terse"], repeats=2)
    cache = SqlCompletionCache(repo)
    first = await Runner(qa, client_factory=fake.client, cache=cache, cache_mode="use").run()
    completions = [b for b in fake.requests if "format" not in b.get("output_config", {})]
    assert len(completions) == 4 * 2  # each sample is its own call, not a cache hit
    assert not any(r.cached for r in first.results)
    assert cache.stats().entries == 8

    fake.requests.clear()
    second = await Runner(qa, client_factory=fake.client, cache=cache, cache_mode="use").run()
    assert all(r.cached for r in second.results)
    assert all("format" in b["output_config"] for b in fake.requests)


# --------------------------------------------------------------------------- regression


def test_hierarchical_bootstrap_ci():
    assert hierarchical_bootstrap_ci([]) is None
    assert hierarchical_bootstrap_ci([([1.0], [1.0])]) is None
    same = [([1.0, 1.0], [0.0, 0.0])] * 5
    assert hierarchical_bootstrap_ci(same) == (1.0, 1.0)
    groups = [([1.0, 0.0, 1.0], [1.0, 1.0, 1.0]) for _ in range(10)]
    assert hierarchical_bootstrap_ci(groups) == hierarchical_bootstrap_ci(groups)  # seeded
    lo, hi = hierarchical_bootstrap_ci(groups)
    assert lo < -1 / 3 < hi
    # Within-case noise widens the interval compared with a bootstrap on the case means.
    flat = bootstrap_ci([-1 / 3] * 10)
    assert flat == (pytest.approx(-1 / 3), pytest.approx(-1 / 3))
    assert hi - lo > 0.1


def test_noisy_drop_is_not_significant_with_repeats():
    # Head loses one sample out of three on half of the cases: a real-looking 0.17 drop
    # that the sample noise cannot rule out on only four cases.
    base = repeated("a", [[1, 1, 1]] * 4)
    head = repeated("b", [[1, 0, 1], [1, 1, 1], [0, 1, 1], [1, 1, 1]])
    loose = compare(base, head, Thresholds(max_drop=0.05))
    assert loose.scorers[0].status == "regressed"
    assert loose.scorers[0].ci_low is not None
    assert loose.scorers[0].ci_low < 0
    strict = compare(base, head, Thresholds(max_drop=0.05, require_significant=True))
    d = strict.scorers[0]
    assert d.delta == pytest.approx(-2 / 12)
    assert d.n_paired == 4
    assert not d.significant
    assert d.status == "unchanged"
    assert strict.passed


def test_consistent_drop_with_repeats_is_significant():
    base = repeated("a", [[1, 1, 1]] * 8)
    head = repeated("b", [[0, 0, 0]] * 4 + [[1, 1, 1]] * 4)
    cmp = compare(base, head, Thresholds(max_drop=0.1, require_significant=True))
    assert cmp.scorers[0].significant
    assert not cmp.passed
    assert cmp.counts["regressed_cases"] == 4


def test_case_diffs_use_majority_and_pass_rates():
    base = repeated("a", [[1, 1, 1], [1, 1, 0], [0, 0, 0]])
    head = repeated("b", [[1, 0, 0], [1, 1, 1], [0, 1, 0]])
    cases = {c.case_id: c for c in compare(base, head).cases}
    assert cases["c0"].change == "regressed"
    assert cases["c0"].head_pass_rate == pytest.approx(1 / 3)
    assert cases["c0"].head_flaky
    assert cases["c1"].change == "changed"  # majority pass on both sides, scores moved
    assert cases["c1"].scorer_deltas["acc"] == pytest.approx(1 / 3)
    assert not cases["c1"].head_flaky
    assert cases["c2"].change == "changed"
    assert cases["c2"].base_pass_rate == 0


def test_flaky_rate_gate():
    head = repeated("b", [[1, 0], [1, 1], [0, 1], [1, 1]])
    assert compare(None, head, Thresholds()).passed
    ok = compare(None, head, Thresholds(max_flaky_rate=0.5))
    assert ok.passed
    assert ok.too_flaky == []
    bad = compare(None, head, Thresholds(max_flaky_rate=0.25))
    assert not bad.passed
    assert bad.too_flaky == ["p/m"]
    assert "2/4 cases flaky across 2 repeats" in bad.reasons[0]
    assert bad.counts["flaky_cases"] == 2


def test_markdown_mentions_repeats_and_flaky_cases():
    base = repeated("a", [[1, 1, 1]] * 3)
    head = repeated("b", [[1, 0, 0], [0, 0, 0], [1, 1, 1]])
    md = run_markdown(head)
    assert "sampled **3** times" in md
    assert "pass^3" in md
    cmp_md = comparison_markdown(compare(base, head, Thresholds(max_drop=0.1)))
    assert "`c0` (passed 33% of repeats)" in cmp_md
    assert "`c1`: o0" in cmp_md  # consistently failing: no rate shown


# --------------------------------------------------------------------------- CLI + API


def test_cli_repeats_override_and_flaky_columns(tmp_path, monkeypatch):
    from llm_eval.config import get_settings

    monkeypatch.setenv("LLM_EVAL_DATABASE_URL", f"sqlite:///{tmp_path / 'r.db'}")
    monkeypatch.setenv("COLUMNS", "200")
    get_settings.cache_clear()
    try:
        cli = CliRunner()
        res = cli.invoke(app, ["run", str(FLAKY), "--baseline", "none", "--repeats", "3"])
        assert res.exit_code == 0, res.output
        assert "pass^3" in res.output
        assert "3 repeats per case" in res.output
        bad = cli.invoke(app, ["run", str(FLAKY), "--repeats", "0"])
        assert bad.exit_code == 2
    finally:
        get_settings.cache_clear()
