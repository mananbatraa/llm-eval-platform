"""Compare two runs and decide whether the head run regressed against the baseline.

For each ``prompt x model`` cell and scorer we report the mean delta plus a paired
bootstrap 95% confidence interval over the cases both runs share. When a suite samples each
case several times (``repeats``), the bootstrap is hierarchical: it resamples cases, then
resamples the repeats within each case on both sides, so the interval widens with the
model's own run-to-run noise instead of treating one lucky sample as the truth. A scorer *regresses*
when its mean drops by more than ``max_drop`` (and, with ``require_significant``, when the
interval also excludes zero). Absolute floors (``min_score``) are checked on the head run
alone, so they gate even the very first run.
"""

from __future__ import annotations

import random
import statistics
from typing import Literal

from pydantic import BaseModel, Field

from llm_eval.results import CaseResult, RunReport, group_by_case
from llm_eval.suite import Thresholds

EPS = 1e-9
BOOTSTRAP_SAMPLES = 2000

ScorerStatus = Literal["regressed", "improved", "unchanged", "below_min", "new", "missing"]
CaseChange = Literal["regressed", "fixed", "changed", "same", "new", "missing"]


class ScorerDiff(BaseModel):
    cell: str
    base_cell: str | None = None
    scorer: str
    base_mean: float | None
    head_mean: float | None
    delta: float | None
    n_paired: int = 0
    ci_low: float | None = None
    ci_high: float | None = None
    significant: bool = False
    min_score: float | None = None
    status: ScorerStatus


class CaseDiff(BaseModel):
    cell: str
    case_id: str
    change: CaseChange
    base_overall: float | None
    head_overall: float | None
    base_passed: bool | None
    head_passed: bool | None
    base_output: str | None = None
    head_output: str | None = None
    base_error: str | None = None
    head_error: str | None = None
    base_pass_rate: float | None = Field(default=None, description="Share of repeats passed")
    head_pass_rate: float | None = None
    head_flaky: bool = False
    scorer_deltas: dict[str, float] = Field(default_factory=dict)


class Comparison(BaseModel):
    base_id: str | None
    head_id: str
    suite_name: str
    same_config: bool
    passed: bool
    reasons: list[str]
    thresholds: Thresholds
    cell_pairs: dict[str, str]
    scorers: list[ScorerDiff]
    cases: list[CaseDiff]
    counts: dict[str, int]
    base_cost_usd: float | None = None
    head_cost_usd: float | None = None
    over_budget: bool = False
    too_flaky: list[str] = Field(
        default_factory=list, description="Cells over thresholds.max_flaky_rate"
    )


def bootstrap_ci(
    diffs: list[float], *, samples: int = BOOTSTRAP_SAMPLES, seed: int = 0
) -> tuple[float, float] | None:
    """Percentile bootstrap 95% CI of the mean of paired differences."""
    n = len(diffs)
    if n < 2:
        return None
    if all(abs(d - diffs[0]) < EPS for d in diffs):
        return diffs[0], diffs[0]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diffs, k=n)) for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def hierarchical_bootstrap_ci(
    groups: list[tuple[list[float], list[float]]],
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = 0,
) -> tuple[float, float] | None:
    """95% CI of the mean per-case difference when cases have several samples.

    ``groups`` holds ``(head_values, base_values)`` per case. Each bootstrap draw resamples
    the cases, then the repeats inside each drawn case (head and base independently).
    """
    n = len(groups)
    if n == 0 or (n < 2 and all(len(h) < 2 and len(b) < 2 for h, b in groups)):
        return None
    point = [statistics.fmean(h) - statistics.fmean(b) for h, b in groups]
    constant = all(max(v) - min(v) < EPS for h, b in groups for v in (h, b))
    if constant and all(abs(d - point[0]) < EPS for d in point):
        # No spread within cases and the same difference everywhere: nothing to estimate.
        return point[0], point[0]
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        total = 0.0
        for h, b in rng.choices(groups, k=n):
            total += statistics.fmean(rng.choices(h, k=len(h))) - statistics.fmean(
                rng.choices(b, k=len(b))
            )
        means.append(total / n)
    means.sort()
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def pair_cells(base: RunReport, head: RunReport) -> dict[str, str]:
    """Map head cell -> base cell. Same keys pair up; a single-cell-vs-single-cell
    comparison (e.g. model A vs model B) pairs the two cells."""
    base_cells = set(base.summary.cells)
    head_cells = set(head.summary.cells)
    shared = {c: c for c in head_cells & base_cells}
    if shared:
        return dict(sorted(shared.items()))
    if len(base_cells) == 1 and len(head_cells) == 1:
        return {next(iter(head_cells)): next(iter(base_cells))}
    return {}


def _by_cell_case(report: RunReport) -> dict[str, dict[str, list[CaseResult]]]:
    """cell -> case id -> that case's results (one per repeat, in repeat order)."""
    by_cell: dict[str, list[CaseResult]] = {}
    for r in report.results:
        by_cell.setdefault(r.cell, []).append(r)
    return {cell: group_by_case(rows) for cell, rows in by_cell.items()}


def _values(rows: list[CaseResult], scorer: str) -> list[float]:
    return [r.scores[scorer].value for r in rows if scorer in r.scores]


def _flaky_failures(head: RunReport, thresholds: Thresholds) -> list[str]:
    limit = thresholds.max_flaky_rate
    if limit is None:
        return []
    return [
        key
        for key, cell in head.summary.cells.items()
        if cell.n_cases and len(cell.flaky_cases) / cell.n_cases > limit + EPS
    ]


def _floor_failures(head: RunReport, thresholds: Thresholds) -> list[ScorerDiff]:
    out = []
    for cell_key, cell in head.summary.cells.items():
        for scorer, floor in thresholds.min_score.items():
            stats = cell.scorers.get(scorer)
            if stats is not None and stats.mean + EPS < floor:
                out.append(
                    ScorerDiff(
                        cell=cell_key,
                        scorer=scorer,
                        base_mean=None,
                        head_mean=stats.mean,
                        delta=None,
                        min_score=floor,
                        status="below_min",
                    )
                )
    return out


def compare(
    base: RunReport | None,
    head: RunReport,
    thresholds: Thresholds | None = None,
    *,
    cell_pairs: dict[str, str] | None = None,
) -> Comparison:
    thresholds = thresholds or Thresholds()
    scorer_diffs: list[ScorerDiff] = []
    case_diffs: list[CaseDiff] = []
    reasons: list[str] = []

    floors = _floor_failures(head, thresholds)
    for f in floors:
        reasons.append(f"{f.cell} {f.scorer}: {f.head_mean:.3f} below the floor {f.min_score:.3f}")

    # The budget is checked on the head alone, like the floors. An unknown cost (no price
    # for the model) cannot exceed it; `llm-eval run` warns about unpriced models instead.
    head_cost = head.summary.cost_usd
    over_budget = (
        thresholds.max_cost_usd is not None
        and head_cost is not None
        and head_cost > thresholds.max_cost_usd + EPS
    )
    if over_budget:
        reasons.append(
            f"estimated cost ${head_cost:.4f} exceeds the budget ${thresholds.max_cost_usd:.4f}"
        )

    too_flaky = _flaky_failures(head, thresholds)
    for key in too_flaky:
        cell = head.summary.cells[key]
        reasons.append(
            f"{key}: {len(cell.flaky_cases)}/{cell.n_cases} cases flaky across "
            f"{cell.repeats} repeats (allowed {thresholds.max_flaky_rate:.0%})"
        )

    pairs: dict[str, str] = {}
    if base is not None:
        pairs = cell_pairs if cell_pairs is not None else pair_cells(base, head)
        base_rows = _by_cell_case(base)
        head_rows = _by_cell_case(head)
        for head_cell, base_cell in pairs.items():
            h_cases = head_rows.get(head_cell, {})
            b_cases = base_rows.get(base_cell, {})
            h_stats = (
                head.summary.cells[head_cell].scorers if head_cell in head.summary.cells else {}
            )
            b_stats = (
                base.summary.cells[base_cell].scorers if base_cell in base.summary.cells else {}
            )
            for scorer in sorted(set(h_stats) | set(b_stats)):
                hs, bs = h_stats.get(scorer), b_stats.get(scorer)
                if hs is None or bs is None:
                    scorer_diffs.append(
                        ScorerDiff(
                            cell=head_cell,
                            base_cell=base_cell,
                            scorer=scorer,
                            base_mean=bs.mean if bs else None,
                            head_mean=hs.mean if hs else None,
                            delta=None,
                            status="new" if bs is None else "missing",
                        )
                    )
                    continue
                groups = [
                    (hv, bv)
                    for c in sorted(set(h_cases) & set(b_cases))
                    if (hv := _values(h_cases[c], scorer)) and (bv := _values(b_cases[c], scorer))
                ]
                paired = [statistics.fmean(hv) - statistics.fmean(bv) for hv, bv in groups]
                repeated = any(len(hv) > 1 or len(bv) > 1 for hv, bv in groups)
                ci = hierarchical_bootstrap_ci(groups) if repeated else bootstrap_ci(paired)
                delta = hs.mean - bs.mean
                significant = ci is not None and (ci[1] < -EPS or ci[0] > EPS)
                status: ScorerStatus = "unchanged"
                if delta < -thresholds.max_drop - EPS and (
                    significant or not thresholds.require_significant
                ):
                    status = "regressed"
                    reasons.append(
                        f"{head_cell} {scorer}: {bs.mean:.3f} -> {hs.mean:.3f} "
                        f"({delta:+.3f}, allowed -{thresholds.max_drop:.3f})"
                    )
                elif delta > thresholds.max_drop + EPS:
                    status = "improved"
                scorer_diffs.append(
                    ScorerDiff(
                        cell=head_cell,
                        base_cell=base_cell,
                        scorer=scorer,
                        base_mean=bs.mean,
                        head_mean=hs.mean,
                        delta=delta,
                        n_paired=len(paired),
                        ci_low=ci[0] if ci else None,
                        ci_high=ci[1] if ci else None,
                        significant=significant,
                        min_score=thresholds.min_score.get(scorer),
                        status=status,
                    )
                )
            case_diffs.extend(_case_diffs(head_cell, b_cases, h_cases, head.weights))
    scorer_diffs.extend(floors)

    counts = {
        "regressed_scorers": sum(d.status == "regressed" for d in scorer_diffs),
        "improved_scorers": sum(d.status == "improved" for d in scorer_diffs),
        "below_min": len(floors),
        "regressed_cases": sum(c.change == "regressed" for c in case_diffs),
        "fixed_cases": sum(c.change == "fixed" for c in case_diffs),
        "changed_cases": sum(c.change == "changed" for c in case_diffs),
        "flaky_cases": head.summary.n_flaky,
    }
    return Comparison(
        base_id=base.id if base else None,
        head_id=head.id,
        suite_name=head.suite_name,
        same_config=base is not None and base.suite_hash == head.suite_hash,
        passed=not reasons,
        reasons=reasons,
        thresholds=thresholds,
        cell_pairs=pairs,
        scorers=scorer_diffs,
        cases=case_diffs,
        counts=counts,
        too_flaky=too_flaky,
        base_cost_usd=base.summary.cost_usd if base else None,
        head_cost_usd=head_cost,
        over_budget=over_budget,
    )


def _pass_rate(rows: list[CaseResult]) -> float:
    return sum(r.passed for r in rows) / len(rows)


def _case_diffs(
    cell: str,
    base_cases: dict[str, list[CaseResult]],
    head_cases: dict[str, list[CaseResult]],
    weights: dict[str, float],
) -> list[CaseDiff]:
    """Per-case changes. With repeats a case *passes* when most of its repeats pass, scores
    are averaged over repeats, and the outputs shown are the first repeat's."""
    out = []
    for case_id in sorted(set(base_cases) | set(head_cases)):
        b, h = base_cases.get(case_id), head_cases.get(case_id)
        b_rate = _pass_rate(b) if b else None
        h_rate = _pass_rate(h) if h else None
        b_passed = None if b_rate is None else b_rate >= 0.5
        h_passed = None if h_rate is None else h_rate >= 0.5
        change: CaseChange
        deltas: dict[str, float] = {}
        if b is None:
            change = "new"
        elif h is None:
            change = "missing"
        else:
            shared = sorted(set(h[0].scores) & set(b[0].scores))
            for k in shared:
                hv, bv = _values(h, k), _values(b, k)
                d = statistics.fmean(hv) - statistics.fmean(bv) if hv and bv else 0.0
                if abs(d) > EPS:
                    deltas[k] = d
            if b_passed and not h_passed:
                change = "regressed"
            elif h_passed and not b_passed:
                change = "fixed"
            elif deltas or [r.output for r in b] != [r.output for r in h]:
                change = "changed"
            else:
                change = "same"
        out.append(
            CaseDiff(
                cell=cell,
                case_id=case_id,
                change=change,
                base_overall=statistics.fmean(r.overall(weights) for r in b) if b else None,
                head_overall=statistics.fmean(r.overall(weights) for r in h) if h else None,
                base_passed=b_passed,
                head_passed=h_passed,
                base_output=b[0].output if b else None,
                head_output=h[0].output if h else None,
                base_error=b[0].error if b else None,
                head_error=h[0].error if h else None,
                base_pass_rate=b_rate,
                head_pass_rate=h_rate,
                head_flaky=h_rate is not None and 0 < h_rate < 1,
                scorer_deltas=deltas,
            )
        )
    return out
