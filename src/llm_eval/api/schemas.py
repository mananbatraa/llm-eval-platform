from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from llm_eval.calibration import ReviewerName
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


class ReviewItemOut(BaseModel):
    """An answer to label. Deliberately without the scorer's verdict, so that reviewers
    judge the answer instead of agreeing with the judge."""

    key: str
    case_id: str
    rendered_prompt: str
    expected: Any
    output: str | None
    n_results: int = Field(description="Results in the run that share this answer")


class ReviewOut(BaseModel):
    scorer: str
    total: int = Field(description="Distinct answers the scorer graded")
    labelled: int = Field(description="Answers this reviewer has labelled")
    items: list[ReviewItemOut] = Field(
        description="Answers this reviewer has yet to label, in random order"
    )


class LabelIn(BaseModel):
    scorer: str = Field(min_length=1, max_length=200)
    key: str = Field(pattern=r"^[0-9a-f]{64}$")
    reviewer: ReviewerName = ""
    passed: bool
    note: str = Field(default="", max_length=2000)
