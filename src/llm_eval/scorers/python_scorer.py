from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from typing import Any, cast

from llm_eval.errors import SuiteError
from llm_eval.results import Score
from llm_eval.scorers.base import ScoreContext
from llm_eval.suite import PythonScorerSpec


def _resolve(path: str) -> Callable[..., Any]:
    module_name, func_name = path.split(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise SuiteError(f"cannot import scorer module {module_name!r}: {exc}") from exc
    func: Any = getattr(module, func_name, None)
    if not callable(func):
        raise SuiteError(f"{path!r} is not a callable")
    return cast(Callable[..., Any], func)


def coerce(result: Any) -> Score:
    if isinstance(result, Score):
        return result
    if isinstance(result, bool):
        return Score(value=float(result), passed=result)
    if isinstance(result, (int, float)):
        value = max(0.0, min(1.0, float(result)))
        return Score(value=value, passed=value >= 0.5)
    if isinstance(result, dict):
        return Score.model_validate(result)
    raise TypeError(f"scorer returned {type(result).__name__}; expected Score/bool/float/dict")


class PythonScorer:
    """Calls a user function ``f(ctx, **params)``; may be sync or async."""

    def __init__(self, spec: PythonScorerSpec) -> None:
        self.spec = spec
        self.key = spec.key
        self.weight = spec.weight
        self.func = _resolve(spec.function)

    async def score(self, ctx: ScoreContext) -> Score:
        result = self.func(ctx, **self.spec.params)
        if inspect.isawaitable(result):
            result = await result
        return coerce(result)
