"""Deterministic text scorers: exact match, contains, regex."""

from __future__ import annotations

import re

from llm_eval.results import Score
from llm_eval.scorers.base import ScoreContext, binary, expected_text
from llm_eval.suite import ContainsSpec, ExactMatchSpec, RegexSpec


class ExactMatchScorer:
    def __init__(self, spec: ExactMatchSpec) -> None:
        self.spec = spec
        self.key = spec.key
        self.weight = spec.weight

    def _norm(self, s: str) -> str:
        if self.spec.strip:
            s = " ".join(s.split())
        return s if self.spec.case_sensitive else s.casefold()

    async def score(self, ctx: ScoreContext) -> Score:
        exp = expected_text(ctx.expected)
        if exp is None:
            return binary(False, "case has no expected value")
        ok = self._norm(ctx.output) == self._norm(exp)
        return binary(ok, "matches expected" if ok else f"expected {exp!r}")


class ContainsScorer:
    def __init__(self, spec: ContainsSpec) -> None:
        self.spec = spec
        self.key = spec.key
        self.weight = spec.weight

    async def score(self, ctx: ScoreContext) -> Score:
        needles = list(self.spec.values)
        if self.spec.use_expected and ctx.expected is not None:
            exp = ctx.expected
            needles += [str(v) for v in exp] if isinstance(exp, list) else [str(exp)]
        if not needles:
            return binary(False, "nothing to look for: set `values` or `use_expected`")
        hay = ctx.output if self.spec.case_sensitive else ctx.output.casefold()
        found = [n for n in needles if (n if self.spec.case_sensitive else n.casefold()) in hay]
        missing = [n for n in needles if n not in found]
        if self.spec.mode == "any":
            return binary(bool(found), f"found {found}" if found else f"none of {needles}")
        value = len(found) / len(needles)
        reason = "all present" if not missing else f"missing {missing}"
        return Score(value=value, passed=not missing, reason=reason, details={"missing": missing})


class RegexScorer:
    def __init__(self, spec: RegexSpec) -> None:
        self.spec = spec
        self.key = spec.key
        self.weight = spec.weight
        self.pattern = re.compile(spec.pattern, re.IGNORECASE if spec.ignore_case else 0)

    async def score(self, ctx: ScoreContext) -> Score:
        text = ctx.output.strip()
        m = self.pattern.fullmatch(text) if self.spec.full_match else self.pattern.search(text)
        matched = m is not None
        ok = matched != self.spec.negate
        if self.spec.negate:
            reason = "pattern absent" if ok else f"forbidden match {m.group(0)!r}" if m else ""
        else:
            reason = f"matched {m.group(0)!r}" if m else f"no match for /{self.spec.pattern}/"
        return binary(ok, reason)
