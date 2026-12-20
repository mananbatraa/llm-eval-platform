"""Executes a suite: every ``prompt x model x case`` cell, concurrently, then scores it."""

from __future__ import annotations

import asyncio
import itertools
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from functools import cache

import anthropic

from llm_eval.config import DEFAULT_JUDGE_MODEL
from llm_eval.errors import LLMEvalError
from llm_eval.providers import CompletionRequest, Provider, build_provider
from llm_eval.results import CaseResult, RunReport, Score, summarize
from llm_eval.scorers import ScoreContext, Scorer, build_scorer
from llm_eval.suite import Case, PromptSpec, Suite, render

ResultCallback = Callable[[int, int, CaseResult], None]


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


class Runner:
    def __init__(
        self,
        suite: Suite,
        *,
        client_factory: Callable[[], anthropic.AsyncAnthropic] | None = None,
        judge_model: str = DEFAULT_JUDGE_MODEL,
        concurrency: int = 8,
        timeout_s: float = 120.0,
        providers: dict[str, Provider] | None = None,
        scorers: list[Scorer] | None = None,
    ) -> None:
        self.suite = suite
        self.concurrency = concurrency
        self.timeout_s = timeout_s
        # One shared client: connection pooling across all model calls and judges.
        shared = cache(client_factory or anthropic.AsyncAnthropic)
        self.providers = providers or {m.id: build_provider(m, shared) for m in suite.models}
        self.scorers = scorers or [
            build_scorer(s, client_factory=shared, judge_model=judge_model) for s in suite.scorers
        ]
        self.weights = {s.key: s.weight for s in self.scorers}

    async def _score_one(self, scorer: Scorer, ctx: ScoreContext) -> Score:
        try:
            async with asyncio.timeout(self.timeout_s):
                return await scorer.score(ctx)
        except TimeoutError:
            return Score(value=0, passed=False, reason="scorer timed out", details={"error": True})
        except Exception as exc:  # a broken scorer must not sink the whole run
            msg = str(exc) if isinstance(exc, LLMEvalError) else f"{type(exc).__name__}: {exc}"
            return Score(
                value=0, passed=False, reason=f"scorer error: {msg}", details={"error": True}
            )

    async def _run_cell(self, prompt: PromptSpec, model_id: str, case: Case) -> CaseResult:
        rendered = render(prompt.template, case)
        system = render(prompt.system, case) if prompt.system else None
        result = CaseResult(
            case_id=case.id,
            prompt_id=prompt.id,
            model_id=model_id,
            vars=case.vars,
            expected=case.expected,
            rendered_prompt=rendered,
        )
        request = CompletionRequest(
            case_id=case.id, prompt=rendered, system=system, expected=case.expected
        )
        try:
            async with asyncio.timeout(self.timeout_s):
                completion = await self.providers[model_id].complete(request)
        except TimeoutError:
            result.error = f"model timed out after {self.timeout_s:g}s"
        except LLMEvalError as exc:
            result.error = str(exc)
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {exc}"
        if result.error is not None:
            result.scores = {
                s.key: Score(value=0, passed=False, reason="not scored: model call failed")
                for s in self.scorers
            }
            return result

        result.output = completion.text
        result.latency_ms = round(completion.latency_ms, 2)
        result.input_tokens = completion.input_tokens
        result.output_tokens = completion.output_tokens
        ctx = ScoreContext(
            case=case,
            output=completion.text,
            rendered_prompt=rendered,
            prompt_id=prompt.id,
            model_id=model_id,
        )
        scores = await asyncio.gather(*(self._score_one(s, ctx) for s in self.scorers))
        result.scores = {s.key: sc for s, sc in zip(self.scorers, scores, strict=True)}
        return result

    async def run(
        self,
        *,
        run_id: str | None = None,
        label: str | None = None,
        git_sha: str | None = None,
        git_branch: str | None = None,
        on_result: ResultCallback | None = None,
    ) -> RunReport:
        started = datetime.now(UTC)
        t0 = time.perf_counter()
        cells = list(
            itertools.product(self.suite.prompts, self.suite.models, self.suite.dataset.cases)
        )
        sem = asyncio.Semaphore(self.concurrency)
        done = 0

        async def guarded(prompt: PromptSpec, model_id: str, case: Case) -> CaseResult:
            nonlocal done
            async with sem:
                res = await self._run_cell(prompt, model_id, case)
            done += 1
            if on_result:
                on_result(done, len(cells), res)
            return res

        results = await asyncio.gather(*(guarded(p, m.id, c) for p, m, c in cells))
        return RunReport(
            id=run_id or new_run_id(),
            suite_name=self.suite.name,
            suite_hash=self.suite.config_hash(),
            label=label,
            git_sha=git_sha,
            git_branch=git_branch,
            created_at=started,
            finished_at=datetime.now(UTC),
            duration_s=round(time.perf_counter() - t0, 3),
            weights=self.weights,
            summary=summarize(list(results), self.weights),
            results=list(results),
        )
