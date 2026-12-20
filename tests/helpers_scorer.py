"""Custom scorer functions used by tests (imported via `python` scorer specs)."""

from __future__ import annotations

from llm_eval.results import Score
from llm_eval.scorers.base import ScoreContext


def length_ok(ctx: ScoreContext, max_len: int = 10) -> bool:
    return len(ctx.output) <= max_len


async def half(ctx: ScoreContext) -> float:
    return 0.5


def as_dict(ctx: ScoreContext) -> dict[str, object]:
    return {"value": 0.25, "passed": False, "reason": "dict"}


def as_score(ctx: ScoreContext) -> Score:
    return Score(value=1, passed=True, reason="score")


def bad(ctx: ScoreContext) -> str:
    return "nope"


NOT_CALLABLE = 3
