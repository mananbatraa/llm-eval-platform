from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from llm_eval.results import CaseResult, CellSummary, RunReport, RunSummary


class RunOut(BaseModel):
    """A run without its per-case results."""

    id: str
    suite_name: str
    suite_hash: str
    status: str
    label: str | None
    git_sha: str | None
    git_branch: str | None
    created_at: datetime
    finished_at: datetime | None
    duration_s: float | None
    error: str | None
    weights: dict[str, float]
    summary: RunSummary

    @classmethod
    def of(cls, r: RunReport) -> RunOut:
        return cls.model_validate(r.model_dump(exclude={"results"}))


class ResultOut(CaseResult):
    passed_all: bool
    overall_score: float


class ResultPage(BaseModel):
    total: int
    items: list[ResultOut]


class SuiteOut(BaseModel):
    name: str
    run_count: int
    last_run_at: datetime | None
    latest_run_id: str | None
    latest_overall: float | None
    latest_pass_rate: float | None


class SuiteFileOut(BaseModel):
    file: str
    name: str | None
    valid: bool
    error: str | None = None
    models: list[str] = Field(default_factory=list)
    prompts: list[str] = Field(default_factory=list)
    n_cases: int = 0
    repeats: int = 1


class TrendPoint(BaseModel):
    run_id: str
    created_at: datetime
    git_sha: str | None
    git_branch: str | None
    label: str | None
    overall: float
    pass_rate: float
    cells: dict[str, CellSummary]


class StartRunIn(BaseModel):
    suite_file: str = Field(description="File name inside LLM_EVAL_SUITES_DIR")
    models: list[str] | None = None
    prompts: list[str] | None = None
    label: str | None = Field(default=None, max_length=200)
    repeats: int | None = Field(default=None, ge=1, le=50, description="Samples per case")
    cache: Literal["off", "use", "refresh"] | None = Field(
        default=None, description="Response cache mode (default: LLM_EVAL_CACHE_MODE)"
    )


class StartRunOut(BaseModel):
    run_id: str
    status: Literal["running"]
