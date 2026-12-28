"""REST API for the dashboard: suites, runs, results, comparisons and trends."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import anthropic
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from llm_eval import __version__
from llm_eval.api.schemas import (
    LabelIn,
    ResultOut,
    ResultPage,
    ReviewItemOut,
    ReviewOut,
    RunOut,
    StartRunIn,
    StartRunOut,
    SuiteFileOut,
    SuiteOut,
    TrendPoint,
)
from llm_eval.calibration import (
    Calibration,
    HumanLabel,
    ReviewerName,
    calibrate,
    hide_unlabelled,
    review_items,
    run_scorers,
)
from llm_eval.config import Settings, get_settings
from llm_eval.errors import LLMEvalError, NotFoundError, SuiteError
from llm_eval.regression import Comparison, compare
from llm_eval.runner import new_run_id
from llm_eval.service import execute
from llm_eval.storage import Repository
from llm_eval.suite import Thresholds, load_suite

log = logging.getLogger("llm_eval.api")


def get_repo(request: Request) -> Repository:
    repo: Repository = request.app.state.repo
    return repo


# Module level: FastAPI resolves string annotations against module globals.
RepoDep = Annotated[Repository, Depends(get_repo)]


def create_app(
    settings: Settings | None = None,
    *,
    repo: Repository | None = None,
    client_factory: Callable[[], anthropic.AsyncAnthropic] | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    repository = repo or Repository(settings.database_url)
    repository.create_schema()
    background: set[asyncio.Task[None]] = set()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        for t in background:
            t.cancel()
        await asyncio.gather(*background, return_exceptions=True)

    app = FastAPI(title="llm-eval", version=__version__, lifespan=lifespan)
    app.state.repo = repository
    app.state.settings = settings
    app.state.tasks = background
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["*"],
    )

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(LLMEvalError)
    async def _bad(_: Request, exc: LLMEvalError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=422)

    # ------------------------------------------------------------------ meta

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    # ------------------------------------------------------------------ suites

    @app.get("/api/suites", response_model=list[SuiteOut])
    def list_suites(repo: RepoDep) -> list[dict[str, object]]:
        return repo.suites()

    @app.get("/api/suites/{name}/trend", response_model=list[TrendPoint])
    def trend(
        name: str, repo: RepoDep, limit: Annotated[int, Query(ge=1, le=500)] = 50
    ) -> list[TrendPoint]:
        runs = repo.list_runs(name, limit=limit, status="completed")
        if not runs and not repo.list_runs(name, limit=1):
            raise NotFoundError(f"suite {name!r} has no runs")
        return [
            TrendPoint(
                run_id=r.id,
                created_at=r.created_at,
                git_sha=r.git_sha,
                git_branch=r.git_branch,
                label=r.label,
                overall=r.summary.overall,
                pass_rate=r.summary.pass_rate,
                cells=r.summary.cells,
            )
            for r in reversed(runs)
        ]

    def _suite_path(file: str) -> Path:
        root = settings.suites_dir.resolve()
        path = (root / file).resolve()
        if root not in path.parents or path.suffix not in {".yaml", ".yml"}:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST, "suite_file must be a YAML file in the suites dir"
            )
        if not path.is_file():
            raise NotFoundError(f"suite file {file!r} not found")
        return path

    @app.get("/api/suite-files", response_model=list[SuiteFileOut])
    def suite_files() -> list[SuiteFileOut]:
        root = settings.suites_dir
        out: list[SuiteFileOut] = []
        if not root.is_dir():
            return out
        for path in sorted([*root.glob("*.yaml"), *root.glob("*.yml")]):
            try:
                s = load_suite(path)
            except SuiteError as exc:
                out.append(SuiteFileOut(file=path.name, name=None, valid=False, error=str(exc)))
                continue
            out.append(
                SuiteFileOut(
                    file=path.name,
                    name=s.name,
                    valid=True,
                    models=[m.id for m in s.models],
                    prompts=[p.id for p in s.prompts],
                    n_cases=len(s.dataset.cases),
                    repeats=s.repeats,
                )
            )
        return out

    # ------------------------------------------------------------------ runs

    @app.get("/api/runs", response_model=list[RunOut])
    def list_runs(
        repo: RepoDep,
        suite: str | None = None,
        branch: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> list[RunOut]:
        return [
            RunOut.of(r) for r in repo.list_runs(suite, limit=limit, offset=offset, branch=branch)
        ]

    @app.post("/api/runs", response_model=StartRunOut, status_code=status.HTTP_202_ACCEPTED)
    async def start_run(body: StartRunIn, repo: RepoDep) -> StartRunOut:
        suite = load_suite(_suite_path(body.suite_file)).select(
            models=body.models, prompts=body.prompts, repeats=body.repeats
        )
        run_id = new_run_id()
        repo.start_run(run_id, suite.name, suite.config_hash(), label=body.label)

        async def _go() -> None:
            try:
                await execute(
                    suite,
                    repo=repo,
                    run_id=run_id,
                    label=body.label,
                    concurrency=settings.max_concurrency,
                    timeout_s=settings.request_timeout_s,
                    judge_model=settings.judge_model,
                    client_factory=client_factory,
                    cache_mode=body.cache or settings.cache_mode,
                )
            except Exception:  # execute() already marked the run failed
                log.exception("run %s failed", run_id)

        task = asyncio.create_task(_go())
        background.add(task)
        task.add_done_callback(background.discard)
        return StartRunOut(run_id=run_id, status="running")

    @app.get("/api/runs/{run_id}", response_model=RunOut)
    def get_run(run_id: str, repo: RepoDep) -> RunOut:
        return RunOut.of(repo.get_run(run_id, with_results=False))

    @app.delete("/api/runs/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_run(run_id: str, repo: RepoDep) -> None:
        repo.delete_run(run_id)

    @app.get("/api/runs/{run_id}/results", response_model=ResultPage)
    def results(
        run_id: str,
        repo: RepoDep,
        cell: str | None = None,
        outcome: Literal["passed", "failed", "error", "flaky"] | None = None,
        q: Annotated[str | None, Query(max_length=200)] = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> ResultPage:
        report = repo.get_run(run_id)
        rows = report.results
        if cell:
            rows = [r for r in rows if r.cell == cell]
        if outcome == "passed":
            rows = [r for r in rows if r.passed]
        elif outcome == "failed":
            rows = [r for r in rows if not r.passed]
        elif outcome == "error":
            rows = [r for r in rows if r.error]
        elif outcome == "flaky":
            flaky = {
                (key, case_id)
                for key, c in report.summary.cells.items()
                for case_id in c.flaky_cases
            }
            rows = [r for r in rows if (r.cell, r.case_id) in flaky]
        if q:
            needle = q.casefold()
            rows = [
                r
                for r in rows
                if needle in r.case_id.casefold() or needle in (r.output or "").casefold()
            ]
        page = rows[offset : offset + limit]
        return ResultPage(
            total=len(rows),
            items=[
                ResultOut(
                    **r.model_dump(), passed_all=r.passed, overall_score=r.overall(report.weights)
                )
                for r in page
            ],
        )

    # ------------------------------------------------------------------ human labels

    @app.get("/api/runs/{run_id}/calibration", response_model=list[Calibration])
    def calibration(
        run_id: str, repo: RepoDep, blind_for: ReviewerName | None = None
    ) -> list[Calibration]:
        """Every scorer of the run against the human labels, LLM judges first.

        With ``blind_for``, verdicts on answers that reviewer has not labelled are left out.
        """
        report = repo.get_run(run_id)
        labels = repo.labels(report.suite_name)
        cals = [calibrate(report, name, labels) for name in run_scorers(report)]
        if blind_for is None:
            return cals
        return [
            hide_unlabelled(
                c, {x.key for x in labels if (x.scorer, x.reviewer) == (c.scorer, blind_for)}
            )
            for c in cals
        ]

    @app.get("/api/runs/{run_id}/review", response_model=ReviewOut)
    def review(
        run_id: str,
        scorer: str,
        repo: RepoDep,
        reviewer: ReviewerName = "",
        limit: Annotated[int, Query(ge=1, le=200)] = 20,
    ) -> ReviewOut:
        report = repo.get_run(run_id)
        if scorer not in run_scorers(report):
            raise NotFoundError(f"run {run_id!r} has no scorer {scorer!r}")
        done = {x.key for x in repo.labels(report.suite_name, scorer) if x.reviewer == reviewer}
        items = review_items(report, scorer)
        todo = [i for i in items if i.key not in done]
        return ReviewOut(
            scorer=scorer,
            total=len(items),
            labelled=len(items) - len(todo),
            items=[
                ReviewItemOut(
                    key=i.key,
                    case_id=i.results[0].case_id,
                    rendered_prompt=i.results[0].rendered_prompt,
                    expected=i.results[0].expected,
                    output=i.results[0].output,
                    n_results=len(i.results),
                )
                for i in todo[:limit]
            ],
        )

    @app.put("/api/runs/{run_id}/labels", response_model=HumanLabel)
    def put_label(run_id: str, body: LabelIn, repo: RepoDep) -> HumanLabel:
        report = repo.get_run(run_id)
        item = next((i for i in review_items(report, body.scorer) if i.key == body.key), None)
        if item is None:
            raise NotFoundError(f"run {run_id!r} has no such answer for {body.scorer!r}")
        label = HumanLabel(
            suite=report.suite_name, case_id=item.results[0].case_id, **body.model_dump()
        )
        repo.save_labels([label])
        return label

    @app.delete("/api/runs/{run_id}/labels", status_code=status.HTTP_204_NO_CONTENT)
    def delete_label(
        run_id: str, scorer: str, key: str, repo: RepoDep, reviewer: ReviewerName = ""
    ) -> None:
        report = repo.get_run(run_id, with_results=False)
        repo.delete_label(report.suite_name, scorer, key, reviewer)

    @app.get("/api/compare", response_model=Comparison)
    def compare_runs(
        base: str,
        head: str,
        repo: RepoDep,
        max_drop: Annotated[float, Query(ge=0, le=1)] = 0.05,
    ) -> Comparison:
        return compare(repo.get_run(base), repo.get_run(head), Thresholds(max_drop=max_drop))

    # ------------------------------------------------------------------ dashboard

    dist = settings.web_dist
    if dist is not None and (dist / "index.html").is_file():
        if (dist / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")
        index = dist / "index.html"

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            if path.startswith("api/"):
                raise HTTPException(status.HTTP_404_NOT_FOUND)
            candidate = (dist / path).resolve()
            if path and candidate.is_file() and dist.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(index)

    return app
