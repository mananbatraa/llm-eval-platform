from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from llm_eval.results import Score
from llm_eval.suite import Case


@dataclass(frozen=True)
class ScoreContext:
    case: Case
    output: str
    rendered_prompt: str
    prompt_id: str
    model_id: str

    @property
    def expected(self) -> Any:
        return self.case.expected


class Scorer(Protocol):
    key: str
    weight: float

    async def score(self, ctx: ScoreContext) -> Score: ...


def binary(passed: bool, reason: str = "", **details: Any) -> Score:
    return Score(value=1.0 if passed else 0.0, passed=passed, reason=reason, details=details)


def expected_text(expected: Any) -> str | None:
    if expected is None:
        return None
    return expected if isinstance(expected, str) else str(expected)
