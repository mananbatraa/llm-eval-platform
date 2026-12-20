from __future__ import annotations

import pytest

from llm_eval.regression import bootstrap_ci, compare, pair_cells
from llm_eval.report import comparison_markdown, run_markdown
from llm_eval.suite import Thresholds

from .conftest import make_report, make_result


def run(run_id, values, *, scorer="acc", model="m", error_cases=(), suite_hash="h"):
    return make_report(
        run_id,
        [
            make_result(
                f"c{i}",
                {scorer: v},
                model=model,
                output=f"o{v}",
                error="boom" if f"c{i}" in error_cases else None,
            )
            for i, v in enumerate(values)
        ],
        suite_hash=suite_hash,
    )


def test_bootstrap_ci():
    assert bootstrap_ci([0.5]) is None
    assert bootstrap_ci([-0.1, -0.1, -0.1]) == (-0.1, -0.1)
    lo, hi = bootstrap_ci([-1.0] * 8 + [0.0] * 2)
    assert lo < -0.8 < hi < 0
    assert bootstrap_ci([1, -1, 0, 1]) == bootstrap_ci([1, -1, 0, 1])  # seeded


def test_identical_runs_pass():
    base, head = run("a", [1, 1, 0, 1]), run("b", [1, 1, 0, 1])
    cmp = compare(base, head)
    assert cmp.passed
    assert cmp.same_config
    assert cmp.scorers[0].status == "unchanged"
    assert cmp.scorers[0].delta == 0
    assert cmp.counts["changed_cases"] == 0


def test_drop_beyond_threshold_regresses():
    base, head = run("a", [1] * 10), run("b", [1] * 8 + [0] * 2)
    cmp = compare(base, head, Thresholds(max_drop=0.1))
    d = cmp.scorers[0]
    assert d.status == "regressed"
    assert d.delta == pytest.approx(-0.2)
    assert d.n_paired == 10
    assert d.ci_high is not None
    assert d.ci_high <= 0
    assert not cmp.passed
    assert "1.000 -> 0.800" in cmp.reasons[0]
    assert cmp.counts["regressed_cases"] == 2
    regressed = [c for c in cmp.cases if c.change == "regressed"]
    assert {c.case_id for c in regressed} == {"c8", "c9"}
    assert regressed[0].scorer_deltas == {"acc": -1.0}


def test_drop_within_threshold_passes_and_improvement_is_reported():
    assert compare(run("a", [1] * 10), run("b", [1] * 9 + [0]), Thresholds(max_drop=0.1)).passed
    cmp = compare(run("a", [0] * 4), run("b", [1] * 4))
    assert cmp.scorers[0].status == "improved"
    assert cmp.counts["fixed_cases"] == 4


def test_require_significant_ignores_noisy_drops():
    base = run("a", [1, 0, 1, 0, 1, 0, 1, 0])
    head = run("b", [0, 1, 0, 1, 0, 1, 0, 0])  # -0.125, noisy
    loose = compare(base, head, Thresholds(max_drop=0.05))
    strict = compare(base, head, Thresholds(max_drop=0.05, require_significant=True))
    assert not loose.passed
    assert strict.passed
    assert not strict.scorers[0].significant


def test_min_score_floor_applies_without_baseline():
    head = run("b", [1, 0, 0, 0])
    cmp = compare(None, head, Thresholds(min_score={"acc": 0.5, "other": 0.9}))
    assert not cmp.passed
    assert cmp.counts["below_min"] == 1
    assert "below the floor 0.500" in cmp.reasons[0]
    assert cmp.base_id is None
    assert compare(None, run("c", [1, 1])).passed


def test_errors_count_as_failures():
    base = run("a", [1, 1, 1, 1])
    head = run("b", [1, 1, 1, 0], error_cases={"c3"})
    cmp = compare(base, head)
    case = next(c for c in cmp.cases if c.case_id == "c3")
    assert case.change == "regressed"
    assert case.head_error == "boom"


def test_pairing_rules():
    a = run("a", [1], model="x")
    b = run("b", [1], model="y")
    assert pair_cells(a, b) == {"p/y": "p/x"}  # single cell vs single cell
    multi = make_report(
        "m",
        [make_result("c0", {"acc": 1}, model="x"), make_result("c0", {"acc": 1}, model="z")],
    )
    assert pair_cells(multi, b) == {}
    assert pair_cells(multi, a) == {"p/x": "p/x"}
    cmp = compare(a, b)
    assert cmp.cell_pairs == {"p/y": "p/x"}
    assert cmp.scorers[0].base_cell == "p/x"


def test_new_and_missing_scorers_and_cases():
    base = make_report("a", [make_result("c0", {"acc": 1}), make_result("c1", {"acc": 1})])
    head = make_report(
        "b",
        [make_result("c0", {"acc": 1, "new": 1}), make_result("c2", {"acc": 1, "new": 1})],
        suite_hash="other",
    )
    cmp = compare(base, head)
    statuses = {d.scorer: d.status for d in cmp.scorers}
    assert statuses == {"acc": "unchanged", "new": "new"}
    changes = {c.case_id: c.change for c in cmp.cases}
    assert changes == {"c0": "same", "c1": "missing", "c2": "new"}
    assert not cmp.same_config
    gone = compare(head, base)
    assert {d.scorer: d.status for d in gone.scorers}["new"] == "missing"


def test_markdown_reports():
    base, head = run("a", [1] * 4), run("b", [1, 1, 0, 0])
    md = comparison_markdown(compare(base, head))
    assert "❌ regression detected" in md
    assert "| `p/m` | acc | 100.0% | 50.0% | 🔻-50.0 pts |" in md
    assert "2 case(s) went from pass to fail" in md
    ok = comparison_markdown(compare(None, base))
    assert "✅ no regressions" in ok
    assert "no baseline" in ok
    changed = comparison_markdown(compare(run("a", [1], suite_hash="x"), run("b", [1])))
    assert "suite changed" in changed
    rmd = run_markdown(head)
    assert "| `p/m` | 50.0% | 50.0% | 10 |" in rmd
