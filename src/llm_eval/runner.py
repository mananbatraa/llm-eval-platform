"""Executes a suite: every ``prompt x model x case`` cell, concurrently, then scores it."""

from __future__ import annotations

import asyncio
import functools
import itertools
import logging
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

import anthropic

from llm_eval.config import DEFAULT_JUDGE_MODEL
from llm_eval.errors import LLMEvalError
from llm_eval.pricing import Price, cost_usd, lookup_price
from llm_eval.providers import Completion, CompletionRequest, Provider, build_provider
from llm_eval.results import CaseResult, RunReport, Score, summarize
from llm_eval.scorers import ScoreContext, Scorer, build_scorer
from llm_eval.storage.cache import CacheMode, CompletionCache, cache_key
from llm_eval.suite import AnthropicModelSpec, Case, ModelSpec, PromptSpec, Suite, render

log = logging.getLogger(__name__)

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
        cache: CompletionCache | None = None,
        cache_mode: CacheMode = "off",
    ) -> None:
        self.suite = suite
        self.concurrency = concurrency
        self.timeout_s = timeout_s
        # One shared client: connection pooling across all model calls and judges.
        shared = functools.cache(client_factory or anthropic.AsyncAnthropic)
        self.providers = providers or {m.id: build_provider(m, shared) for m in suite.models}
        self.scorers = scorers or [
            build_scorer(s, client_factory=shared, judge_model=judge_model) for s in suite.scorers
        ]
        self.weights = {s.key: s.weight for s in self.scorers}
        self.specs: dict[str, ModelSpec] = {m.id: m for m in suite.models}
        self.cache = cache if cache_mode != "off" else None
        self.cache_mode = cache_mode

    def model_cost(self, model_id: str, completion: Completion) -> float | None:
        """Estimated price of one completion. A suite ``pricing`` override wins; otherwise
        the model that actually answered (a fallback may differ) is looked up."""
        spec = self.specs.get(model_id)
        price: Price | None = spec.pricing if spec is not None else None
        if price is None:
            price = lookup_price(completion.model)
        if price is None and isinstance(spec, AnthropicModelSpec):
            price = lookup_price(spec.model)
        return cost_usd(price, completion.input_tokens, completion.output_tokens)

    @staticmethod
    def judge_cost(scores: dict[str, Score]) -> float | None:
        costs = [
            cost_usd(
                lookup_price(str(sc.details["judge_model"])),
                sc.details.get("input_tokens"),
                sc.details.get("output_tokens"),
            )
            for sc in scores.values()
            if "judge_model" in sc.details
        ]
        known = [c for c in costs if c is not None]
        return sum(known) if known else None

    def _cache_key(self, model_id: str, request: CompletionRequest) -> str | None:
        if self.cache is None:
            return None
        identity = getattr(self.providers[model_id], "cache_identity", None)
        if identity is None:
            return None
        return cache_key(
            identity(), system=request.system, prompt=request.prompt, sample=request.sample
        )

    async def _complete(self, model_id: str, request: CompletionRequest) -> tuple[Completion, bool]:
        """(completion, served_from_cache). Cache I/O runs off the event loop."""
        key = self._cache_key(model_id, request)
        if key is not None and self.cache is not None and self.cache_mode == "use":
            try:
                hit = await asyncio.to_thread(self.cache.get, key)
            except Exception:  # a broken cache degrades to "miss", never to a failed cell
                log.warning("response cache read failed", exc_info=True)
                hit = None
            if hit is not None:
                return hit, True
        async with asyncio.timeout(self.timeout_s):
            completion = await self.providers[model_id].complete(request)
        if key is not None and self.cache is not None:
            try:
                await asyncio.to_thread(self.cache.put, key, completion)
            except Exception:
                log.warning("response cache write failed", exc_info=True)
        return completion, False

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

    async def _run_cell(
        self, prompt: PromptSpec, model_id: str, case: Case, repeat: int = 0
    ) -> CaseResult:
        rendered = render(prompt.template, case)
        system = render(prompt.system, case) if prompt.system else None
        result = CaseResult(
            case_id=case.id,
            prompt_id=prompt.id,
            model_id=model_id,
            repeat=repeat,
            vars=case.vars,
            expected=case.expected,
            rendered_prompt=rendered,
        )
        request = CompletionRequest(
            case_id=case.id,
            prompt=rendered,
            system=system,
            expected=case.expected,
            sample=repeat,
        )
        try:
            completion, cached = await self._complete(model_id, request)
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
        result.cached = cached
        cost = self.model_cost(model_id, completion)
        result.cost_usd = None if cost is None else round(cost, 8)
        ctx = ScoreContext(
            case=case,
            output=completion.text,
            rendered_prompt=rendered,
            prompt_id=prompt.id,
            model_id=model_id,
        )
        scores = await asyncio.gather(*(self._score_one(s, ctx) for s in self.scorers))
        result.scores = {s.key: sc for s, sc in zip(self.scorers, scores, strict=True)}
        judge = self.judge_cost(result.scores)
        result.judge_cost_usd = None if judge is None else round(judge, 8)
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
            itertools.product(
                self.suite.prompts,
                self.suite.models,
                self.suite.dataset.cases,
                range(self.suite.repeats),
            )
        )
        sem = asyncio.Semaphore(self.concurrency)
        done = 0

        async def guarded(prompt: PromptSpec, model_id: str, case: Case, repeat: int) -> CaseResult:
            nonlocal done
            async with sem:
                res = await self._run_cell(prompt, model_id, case, repeat)
            done += 1
            if on_result:
                on_result(done, len(cells), res)
            return res

        results = await asyncio.gather(*(guarded(p, m.id, c, k) for p, m, c, k in cells))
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
