"""How far can a scorer be trusted? Agreement between its verdicts and human labels.

A human label is a pass/fail verdict on one *answer* (case, prompt, expected value and
output) for one scorer. It is keyed by a hash of that content rather than by run, so labels
carry over to every later run that produces the same answer: change the judge's rubric or
model, replay the outputs from the response cache, and the old labels grade the new judge.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from llm_eval.errors import LLMEvalError
from llm_eval.results import CaseResult, RunReport, Score

BOOTSTRAP_SAMPLES = 2000
MAX_CUTOFFS = 12
EPS = 1e-9


class HumanLabel(BaseModel):
    """A person's verdict on one answer, for the criterion one scorer measures."""

    model_config = ConfigDict(extra="forbid")

    suite: str = Field(min_length=1, max_length=200)
    scorer: str = Field(min_length=1, max_length=200)
    case_id: str = Field(min_length=1, max_length=200)
    key: str = Field(pattern=r"^[0-9a-f]{64}$", description="Hash of the labelled answer")
    passed: bool
    note: str = Field(default="", max_length=2000)


class Confusion(BaseModel):
    """Counts of scorer verdicts against human verdicts (``positive`` = pass)."""

    true_pass: int = 0
    false_pass: int = Field(default=0, description="Scorer passed what the human failed")
    false_fail: int = Field(default=0, description="Scorer failed what the human passed")
    true_fail: int = 0

    @property
    def n(self) -> int:
        return self.true_pass + self.false_pass + self.false_fail + self.true_fail


class CutoffStats(BaseModel):
    """The confusion the scorer would have had by passing every score >= ``cutoff``."""

    cutoff: float
    raw_score: int | None = Field(default=None, description="Same cutoff on the judge's 1-5 scale")
    current: bool = Field(default=False, description="Reproduces the verdicts of this run")
    agreement: float
    kappa: float | None
    false_pass: int
    false_fail: int


class Disagreement(BaseModel):
    key: str
    case_id: str
    cell: str
    repeat: int
    human_passed: bool
    scorer_passed: bool
    value: float
    reason: str
    note: str
    output: str | None


class Calibration(BaseModel):
    run_id: str
    suite_name: str
    scorer: str
    is_judge: bool = Field(description="The scorer is an LLM judge")
    n_answers: int = Field(description="Distinct answers this scorer graded in the run")
    n_labels: int = Field(description="Distinct answers that have a human label")
    n_judgements: int = Field(description="Labelled gradings; repeated answers count each time")
    n_scorer_errors: int = Field(default=0, description="Gradings left out: the scorer failed")
    confusion: Confusion
    agreement: float | None = None
    kappa: float | None = Field(
        default=None, description="Cohen's kappa; None when chance agreement is already total"
    )
    kappa_ci: tuple[float, float] | None = Field(default=None, description="Bootstrap 95% CI")
    strength: str | None = Field(default=None, description="Landis-Koch band of kappa")
    false_pass_rate: float | None = Field(
        default=None, description="Share of human-failed answers the scorer passed"
    )
    false_fail_rate: float | None = Field(
        default=None, description="Share of human-passed answers the scorer failed"
    )
    human_pass_rate: float | None = None
    scorer_pass_rate: float | None = None
    cutoffs: list[CutoffStats] = Field(default_factory=list)
    suggested_cutoff: CutoffStats | None = Field(
        default=None, description="Cutoff with a higher kappa than the current one, if any"
    )
    disagreements: list[Disagreement] = Field(default_factory=list)


@dataclass
class ReviewItem:
    """One distinct answer in a run; every result that produced it shares the label."""

    key: str
    results: list[CaseResult] = field(default_factory=list)


def answer_key(r: CaseResult) -> str:
    """Content hash of everything a grader sees: case, prompt, expected value and output."""
    blob = json.dumps(
        [r.case_id, r.rendered_prompt, r.expected, r.output], sort_keys=True, ensure_ascii=True
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def is_judge_score(s: Score) -> bool:
    return "judge_model" in s.details


def run_scorers(report: RunReport) -> list[str]:
    """Scorers of a run, LLM judges first: they are the ones that need calibrating."""
    judges: dict[str, bool] = {}
    for r in report.results:
        for name, s in r.scores.items():
            judges[name] = judges.get(name, False) or is_judge_score(s)
    return sorted(judges, key=lambda name: (not judges[name], name))


def review_items(report: RunReport, scorer: str) -> list[ReviewItem]:
    """Distinct answers the scorer graded, in hash order.

    Hash order is stable and unrelated to the data, so whichever prefix of the queue a
    person gets through is a random sample and its agreement is an unbiased estimate.
    """
    items: dict[str, ReviewItem] = {}
    for r in report.results:
        if r.error is None and scorer in r.scores:
            key = answer_key(r)
            items.setdefault(key, ReviewItem(key)).results.append(r)
    return [items[k] for k in sorted(items)]


def _kappa(tp: int, fp: int, fn: int, tn: int) -> float | None:
    n = tp + fp + fn + tn
    if n == 0:
        return None
    observed = (tp + tn) / n
    chance = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    if 1 - chance < EPS:
        return None
    return (observed - chance) / (1 - chance)


def cohen_kappa(c: Confusion) -> float | None:
    """Agreement beyond chance: 1 is perfect, 0 is what two independent raters would get.

    ``None`` when both raters gave one and the same verdict to everything: chance agreement
    is then total and the data says nothing about whether the scorer can tell good from bad.
    """
    return _kappa(c.true_pass, c.false_pass, c.false_fail, c.true_fail)


def kappa_ci(
    clusters: list[tuple[int, int, int, int]], *, samples: int = BOOTSTRAP_SAMPLES, seed: int = 0
) -> tuple[float, float] | None:
    """Percentile bootstrap 95% CI of kappa, resampling labelled answers.

    Each cluster is the ``(tp, fp, fn, tn)`` of one answer. Gradings of a repeated answer
    share one human label, so they are drawn together instead of posing as independent.
    """
    if len(clusters) < 2:
        return None
    rng = random.Random(seed)
    patterns = Counter(clusters)
    kinds, weights = list(patterns), list(patterns.values())
    values = []
    for _ in range(samples):
        drawn = Counter(rng.choices(kinds, weights, k=len(clusters)))
        totals = [sum(kind[i] * count for kind, count in drawn.items()) for i in range(4)]
        k = _kappa(*totals)
        if k is not None:  # a resample with a single class has no kappa
            values.append(k)
    if len(values) < samples / 2:
        return None
    values.sort()
    return values[int(0.025 * len(values))], values[max(int(0.975 * len(values)) - 1, 0)]


def strength(kappa: float | None) -> str | None:
    """Landis & Koch (1977) names for ranges of kappa."""
    if kappa is None:
        return None
    if kappa <= 0:
        return "none"
    for limit, name in ((0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
        if kappa <= limit:
            return name
    return "almost perfect"


def _confusion(pairs: Iterable[tuple[bool, bool]]) -> Confusion:
    """Counts from ``(scorer_passed, human_passed)`` pairs."""
    counts = Counter(pairs)
    return Confusion(
        true_pass=counts[True, True],
        false_pass=counts[True, False],
        false_fail=counts[False, True],
        true_fail=counts[False, False],
    )


def _cutoffs(pairs: list[tuple[Score, bool]], *, judge: bool) -> list[CutoffStats]:
    """Agreement at each observed score that could serve as the pass mark.

    The lowest score is skipped, because it would pass everything.
    """
    values = sorted({s.value for s, _ in pairs})[1:]
    current = next(
        (v for v in values if all((s.value >= v - EPS) == s.passed for s, _ in pairs)), None
    )
    out = []
    for v in values:
        c = _confusion((s.value >= v - EPS, human) for s, human in pairs)
        out.append(
            CutoffStats(
                cutoff=v,
                raw_score=round(v * 4) + 1 if judge else None,
                current=v == current,
                agreement=(c.true_pass + c.true_fail) / c.n,
                kappa=cohen_kappa(c),
                false_pass=c.false_pass,
                false_fail=c.false_fail,
            )
        )
    return out


def _suggest(cutoffs: list[CutoffStats], kappa: float | None) -> CutoffStats | None:
    scored = [c for c in cutoffs if c.kappa is not None]
    if not scored:
        return None
    best = max(scored, key=lambda c: (c.kappa or 0.0, c.agreement))
    floor = 0.0 if kappa is None else kappa
    return best if not best.current and (best.kappa or 0.0) > floor + EPS else None


def _thin(cutoffs: list[CutoffStats], best: CutoffStats | None) -> list[CutoffStats]:
    """A readable number of rows: evenly spaced, always keeping the current and best ones.

    A continuous scorer can produce a different value for every answer.
    """
    if len(cutoffs) <= MAX_CUTOFFS:
        return cutoffs
    step = (len(cutoffs) - 1) / (MAX_CUTOFFS - 1)
    kept = {round(i * step) for i in range(MAX_CUTOFFS)}
    return [c for i, c in enumerate(cutoffs) if i in kept or c.current or c is best]


def calibrate(report: RunReport, scorer: str, labels: Mapping[str, HumanLabel]) -> Calibration:
    """Compare one scorer's verdicts in a run with human ``labels`` (keyed by answer)."""
    items = review_items(report, scorer)
    if not items and scorer not in run_scorers(report):
        known = ", ".join(run_scorers(report)) or "none"
        raise LLMEvalError(f"run {report.id!r} has no scorer {scorer!r} (scorers: {known})")

    pairs: list[tuple[Score, bool]] = []
    clusters: list[tuple[int, int, int, int]] = []
    disagreements: list[Disagreement] = []
    n_errors = 0
    judge = any(is_judge_score(r.scores[scorer]) for item in items for r in item.results)
    for item in items:
        label = labels.get(item.key)
        if label is None:
            continue
        graded: list[tuple[bool, bool]] = []
        for r in item.results:
            s = r.scores[scorer]
            if s.details.get("error"):  # the scorer crashed or timed out: not a judgement
                n_errors += 1
                continue
            pairs.append((s, label.passed))
            graded.append((s.passed, label.passed))
            if s.passed != label.passed:
                disagreements.append(
                    Disagreement(
                        key=item.key,
                        case_id=r.case_id,
                        cell=r.cell,
                        repeat=r.repeat,
                        human_passed=label.passed,
                        scorer_passed=s.passed,
                        value=s.value,
                        reason=s.reason,
                        note=label.note,
                        output=r.output,
                    )
                )
        if graded:
            c = _confusion(graded)
            clusters.append((c.true_pass, c.false_pass, c.false_fail, c.true_fail))

    out = Calibration(
        run_id=report.id,
        suite_name=report.suite_name,
        scorer=scorer,
        is_judge=judge,
        n_answers=len(items),
        n_labels=len(clusters),
        n_judgements=len(pairs),
        n_scorer_errors=n_errors,
        confusion=_confusion((s.passed, human) for s, human in pairs),
    )
    if not pairs:
        return out
    c = out.confusion
    human_pass, human_fail = c.true_pass + c.false_fail, c.false_pass + c.true_fail
    out.agreement = (c.true_pass + c.true_fail) / c.n
    out.kappa = cohen_kappa(c)
    out.kappa_ci = kappa_ci(clusters) if out.kappa is not None else None
    out.strength = strength(out.kappa)
    out.false_pass_rate = c.false_pass / human_fail if human_fail else None
    out.false_fail_rate = c.false_fail / human_pass if human_pass else None
    out.human_pass_rate = human_pass / c.n
    out.scorer_pass_rate = (c.true_pass + c.false_pass) / c.n
    cutoffs = _cutoffs(pairs, judge=judge)
    out.suggested_cutoff = _suggest(cutoffs, out.kappa)
    out.cutoffs = _thin(cutoffs, out.suggested_cutoff)
    # Wrongly passed answers first: those are the regressions a gate would miss.
    out.disagreements = sorted(disagreements, key=lambda d: (not d.scorer_passed, d.case_id))
    return out


def gate_failures(cal: Calibration, *, min_kappa: float, min_labels: int) -> list[str]:
    """Why this scorer is not trustworthy enough yet; empty when it is."""
    out = []
    if cal.n_labels < min_labels:
        out.append(f"{cal.scorer}: only {cal.n_labels} labelled answers (need {min_labels})")
    if cal.kappa is None:
        if cal.n_labels:
            out.append(f"{cal.scorer}: kappa is undefined, the labels hold only one verdict")
    elif cal.kappa + EPS < min_kappa:
        out.append(f"{cal.scorer}: kappa {cal.kappa:.2f} is below {min_kappa:.2f}")
    return out


def dump_labels(labels: Iterable[HumanLabel]) -> str:
    """JSON Lines, one label per line, in a stable order so that diffs stay readable."""
    ordered = sorted(labels, key=lambda x: (x.suite, x.scorer, x.case_id, x.key))
    return "".join(x.model_dump_json() + "\n" for x in ordered)


def parse_labels(text: str, *, source: str = "labels") -> list[HumanLabel]:
    out: list[HumanLabel] = []
    seen: dict[tuple[str, str, str], int] = {}
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            label = HumanLabel.model_validate_json(line)
        except ValueError as exc:
            raise LLMEvalError(f"{source}:{n}: not a valid label: {exc}") from exc
        ident = (label.suite, label.scorer, label.key)
        if ident in seen:
            raise LLMEvalError(f"{source}:{n}: same answer already labelled on line {seen[ident]}")
        seen[ident] = n
        out.append(label)
    return out
