"""Orchestration shared by the CLI and the API: run + store, baseline resolution, git info."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import anthropic

from llm_eval.config import DEFAULT_JUDGE_MODEL
from llm_eval.errors import NotFoundError
from llm_eval.results import RunReport
from llm_eval.runner import ResultCallback, Runner, new_run_id
from llm_eval.storage import CacheMode, Repository, SqlCompletionCache
from llm_eval.suite import Suite


def git_info(cwd: Path | None = None) -> tuple[str | None, str | None]:
    """(sha, branch), preferring GitHub Actions variables, then the local checkout."""
    sha = os.environ.get("GITHUB_SHA")
    branch = os.environ.get("GITHUB_HEAD_REF") or os.environ.get("GITHUB_REF_NAME")
    if sha and branch:
        return sha, branch

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=5, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() or None

    return sha or _git("rev-parse", "HEAD"), branch or _git("rev-parse", "--abbrev-ref", "HEAD")


async def execute(
    suite: Suite,
    *,
    repo: Repository | None = None,
    run_id: str | None = None,
    label: str | None = None,
    git_sha: str | None = None,
    git_branch: str | None = None,
    concurrency: int = 8,
    timeout_s: float = 120.0,
    judge_model: str | None = None,
    client_factory: Callable[[], anthropic.AsyncAnthropic] | None = None,
    on_result: ResultCallback | None = None,
    cache_repo: Repository | None = None,
    cache_mode: CacheMode = "off",
) -> RunReport:
    """Run a suite and (optionally) persist it. A failure marks a started run as failed.

    ``cache_repo`` holds the response cache (defaults to ``repo``); it is only consulted
    when ``cache_mode`` is not ``off``.
    """
    run_id = run_id or new_run_id()
    cache_store = cache_repo or repo
    runner = Runner(
        suite,
        cache=SqlCompletionCache(cache_store) if cache_store is not None else None,
        cache_mode=cache_mode,
        client_factory=client_factory,
        judge_model=judge_model or DEFAULT_JUDGE_MODEL,
        concurrency=concurrency,
        timeout_s=timeout_s,
    )
    if repo is not None:
        try:
            repo.get_run(run_id, with_results=False)
        except NotFoundError:
            repo.start_run(
                run_id,
                suite.name,
                suite.config_hash(),
                label=label,
                git_sha=git_sha,
                git_branch=git_branch,
            )
    try:
        report = await runner.run(
            run_id=run_id, label=label, git_sha=git_sha, git_branch=git_branch, on_result=on_result
        )
    except Exception as exc:
        if repo is not None:
            repo.fail_run(run_id, f"{type(exc).__name__}: {exc}")
        raise
    if repo is not None:
        repo.save_report(report)
    return report


def load_report_file(path: Path) -> RunReport:
    return RunReport.model_validate_json(path.read_text(encoding="utf-8"))


def resolve_baseline(
    spec: str | None,
    *,
    suite_name: str,
    head_id: str,
    repo: Repository | None,
    branch: str | None = None,
) -> RunReport | None:
    """``none`` -> no baseline; ``auto`` -> latest completed run of the suite (on ``branch`` if
    given, falling back to any branch); a path to an exported JSON run; or a run id."""
    if spec is None or spec == "none":
        return None
    if spec == "auto":
        if repo is None:
            return None
        found = None
        if branch:
            found = repo.latest_run(suite_name, exclude=head_id, branch=branch)
        return found or repo.latest_run(suite_name, exclude=head_id)
    path = Path(spec)
    if path.suffix == ".json" or path.is_file():
        if not path.is_file():
            raise NotFoundError(f"baseline file not found: {path}")
        return load_report_file(path)
    if repo is None:
        raise NotFoundError(f"baseline run {spec!r} needs a database")
    return repo.get_run(spec)
