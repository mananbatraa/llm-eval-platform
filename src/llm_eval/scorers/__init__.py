"""Scorers grade one model output and return a ``Score`` normalised to 0..1."""

from __future__ import annotations

from collections.abc import Callable

import anthropic

from llm_eval.config import DEFAULT_JUDGE_MODEL
from llm_eval.scorers.base import ScoreContext, Scorer
from llm_eval.scorers.embedding import EmbeddingSimilarityScorer
from llm_eval.scorers.json_schema import JsonSchemaScorer
from llm_eval.scorers.llm_judge import LLMJudgeScorer
from llm_eval.scorers.python_scorer import PythonScorer
from llm_eval.scorers.text import ContainsScorer, ExactMatchScorer, RegexScorer
from llm_eval.suite import (
    ContainsSpec,
    EmbeddingSimilaritySpec,
    ExactMatchSpec,
    JsonSchemaSpec,
    LLMJudgeSpec,
    PythonScorerSpec,
    RegexSpec,
    ScorerSpec,
)

__all__ = ["ScoreContext", "Scorer", "build_scorer"]


def build_scorer(
    spec: ScorerSpec,
    *,
    client_factory: Callable[[], anthropic.AsyncAnthropic] | None = None,
    judge_model: str = DEFAULT_JUDGE_MODEL,
) -> Scorer:
    match spec:
        case ExactMatchSpec():
            return ExactMatchScorer(spec)
        case ContainsSpec():
            return ContainsScorer(spec)
        case RegexSpec():
            return RegexScorer(spec)
        case JsonSchemaSpec():
            return JsonSchemaScorer(spec)
        case EmbeddingSimilaritySpec():
            return EmbeddingSimilarityScorer(spec)
        case LLMJudgeSpec():
            client = client_factory() if client_factory else anthropic.AsyncAnthropic()
            return LLMJudgeScorer(spec, client, judge_model)
        case PythonScorerSpec():
            return PythonScorer(spec)
    raise TypeError(f"unknown scorer spec {type(spec).__name__}")  # pragma: no cover
