"""Result types produced by a run and shared by storage, regression detection, CLI and API."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class Score(BaseModel):
    """One scorer's verdict on one output. ``value`` is normalised to 0..1."""

    value: float = Field(ge=0, le=1)
    passed: bool
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class CaseResult(BaseModel):
    case_id: str
    prompt_id: str
    model_id: str
    repeat: int = Field(default=0, ge=0, description="Sample index when the suite repeats cases")
    vars: dict[str, Any] = Field(default_factory=dict)
    expected: Any = None
    rendered_prompt: str = ""
    output: str | None = None
    error: str | None = None
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = Field(
        default=None, description="Estimated price of the model call (what it cost when made)"
    )
    judge_cost_usd: float | None = Field(
        default=None, description="Estimated price of the LLM-judge calls that scored it"
    )
    cached: bool = Field(default=False, description="Output replayed from the response cache")
    scores: dict[str, Score] = Field(default_factory=dict)

    @property
    def cell(self) -> str:
        return cell_key(self.prompt_id, self.model_id)

    @property
    def spend_usd(self) -> float | None:
        """What producing this output cost in this run: nothing when it came from cache."""
        if self.cost_usd is None:
            return None
        return 0.0 if self.cached else self.cost_usd

    @property
    def passed(self) -> bool:
        return self.error is None and all(s.passed for s in self.scores.values())

    def overall(self, weights: dict[str, float] | None = None) -> float:
        if not self.scores:
            return 0.0
        weights = weights or {}
        total = sum(weights.get(k, 1.0) for k in self.scores)
        return sum(s.value * weights.get(k, 1.0) for k, s in self.scores.items()) / total


class ScorerStats(BaseModel):
    mean: float
    pass_rate: float
    n: int
    stdev: float = 0.0


class CellSummary(BaseModel):
    """Aggregates for one ``prompt x model`` cell."""

    prompt_id: str
    model_id: str
    n_cases: int
    n_errors: int
    pass_rate: float
    overall: float
    scorers: dict[str, ScorerStats]
    repeats: int = Field(default=1, description="Samples per case")
    n_samples: int = Field(default=0, description="Results in the cell (cases x repeats)")
    pass_all_rate: float | None = Field(
        default=None,
        description="Share of cases that passed on every repeat (pass^k); None without repeats",
    )
    flaky_cases: list[str] = Field(
        default_factory=list, description="Cases that passed on some repeats and failed on others"
    )
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    n_cached: int = 0
    cost_usd: float | None = Field(
        default=None, description="Model spend for this run (cached outputs cost nothing)"
    )
    judge_cost_usd: float | None = None
    saved_usd: float | None = Field(
        default=None, description="What the cached outputs would have cost to regenerate"
    )


class RunSummary(BaseModel):
    cells: dict[str, CellSummary] = Field(default_factory=dict)
    overall: float = 0.0
    pass_rate: float = 0.0
    n_results: int = 0
    n_errors: int = 0
    repeats: int = 1
    n_flaky: int = Field(default=0, description="Flaky (cell, case) pairs across all cells")
    n_cached: int = 0
    cost_usd: float | None = Field(
        default=None, description="Total estimated spend: model calls plus judges"
    )
    saved_usd: float | None = None


class RunReport(BaseModel):
    """A complete run: metadata, every case result and the summary."""

    id: str
    suite_name: str
    suite_hash: str
    status: str = "completed"
    label: str | None = None
    git_sha: str | None = None
    git_branch: str | None = None
    created_at: datetime
    finished_at: datetime | None = None
    duration_s: float | None = None
    error: str | None = None
    weights: dict[str, float] = Field(default_factory=dict)
    summary: RunSummary = Field(default_factory=RunSummary)
    results: list[CaseResult] = Field(default_factory=list)


def cell_key(prompt_id: str, model_id: str) -> str:
    return f"{prompt_id}/{model_id}"


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _total(values: Iterable[float | None]) -> float | None:
    """Sum of the known values; ``None`` when none is known (unknown is not $0)."""
    known = [v for v in values if v is not None]
    return round(sum(known), 6) if known else None


def group_by_case(rows: Iterable[CaseResult]) -> dict[str, list[CaseResult]]:
    """Results of one cell grouped by case id, each group ordered by repeat index."""
    out: dict[str, list[CaseResult]] = defaultdict(list)
    for r in rows:
        out[r.case_id].append(r)
    for group in out.values():
        group.sort(key=lambda r: r.repeat)
    return dict(out)


def summarize(results: list[CaseResult], weights: dict[str, float] | None = None) -> RunSummary:
    by_cell: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        by_cell[r.cell].append(r)

    cells: dict[str, CellSummary] = {}
    for key, rows in sorted(by_cell.items()):
        scorer_values: dict[str, list[Score]] = defaultdict(list)
        for r in rows:
            for name, s in r.scores.items():
                scorer_values[name].append(s)
        stats = {
            name: ScorerStats(
                mean=statistics.fmean(s.value for s in scores),
                pass_rate=sum(s.passed for s in scores) / len(scores),
                n=len(scores),
                stdev=statistics.pstdev([s.value for s in scores]) if len(scores) > 1 else 0.0,
            )
            for name, scores in sorted(scorer_values.items())
        }
        latencies = [r.latency_ms for r in rows if r.latency_ms is not None and r.error is None]
        by_case = group_by_case(rows)
        repeats = max(len(g) for g in by_case.values())
        verdicts = {cid: {r.passed for r in g} for cid, g in by_case.items()}
        cells[key] = CellSummary(
            prompt_id=rows[0].prompt_id,
            model_id=rows[0].model_id,
            n_cases=len(by_case),
            repeats=repeats,
            n_samples=len(rows),
            pass_all_rate=(
                sum(v == {True} for v in verdicts.values()) / len(verdicts) if repeats > 1 else None
            ),
            flaky_cases=sorted(cid for cid, v in verdicts.items() if len(v) > 1),
            n_errors=sum(r.error is not None for r in rows),
            pass_rate=sum(r.passed for r in rows) / len(rows),
            overall=statistics.fmean(r.overall(weights) for r in rows),
            scorers=stats,
            latency_p50_ms=_percentile(latencies, 0.5) if latencies else None,
            latency_p95_ms=_percentile(latencies, 0.95) if latencies else None,
            input_tokens=sum(r.input_tokens or 0 for r in rows),
            output_tokens=sum(r.output_tokens or 0 for r in rows),
            n_cached=sum(r.cached for r in rows),
            cost_usd=_total(r.spend_usd for r in rows),
            judge_cost_usd=_total(r.judge_cost_usd for r in rows),
            saved_usd=_total(r.cost_usd for r in rows if r.cached),
        )
    return RunSummary(
        cells=cells,
        overall=statistics.fmean(r.overall(weights) for r in results) if results else 0.0,
        pass_rate=(sum(r.passed for r in results) / len(results)) if results else 0.0,
        n_results=len(results),
        n_errors=sum(r.error is not None for r in results),
        repeats=max((c.repeats for c in cells.values()), default=1),
        n_flaky=sum(len(c.flaky_cases) for c in cells.values()),
        n_cached=sum(r.cached for r in results),
        cost_usd=_total(
            [c.cost_usd for c in cells.values()] + [c.judge_cost_usd for c in cells.values()]
        ),
        saved_usd=_total(c.saved_usd for c in cells.values()),
    )
