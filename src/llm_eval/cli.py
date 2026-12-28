"""``llm-eval`` command line: run suites, compare runs, gate CI on regressions, serve the API."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from llm_eval.calibration import (
    Calibration,
    calibrate,
    dump_labels,
    gate_failures,
    parse_label_files,
    parse_labels,
    run_scorers,
)
from llm_eval.config import Settings, get_settings
from llm_eval.errors import LLMEvalError
from llm_eval.regression import Comparison, compare
from llm_eval.report import calibration_markdown, comparison_markdown, run_markdown, usd
from llm_eval.results import RunReport
from llm_eval.service import execute, git_info, load_report_file, resolve_baseline
from llm_eval.storage import CacheMode, Repository, SqlCompletionCache
from llm_eval.suite import Thresholds, load_suite

app = typer.Typer(
    help="Run YAML-defined LLM evals, track scores over time and fail CI on regressions.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
console = Console(highlight=False)
err = Console(stderr=True, highlight=False)


class CacheModeOpt(StrEnum):
    off = "off"
    use = "use"
    refresh = "refresh"


DbOpt = Annotated[
    str | None, typer.Option("--db", help="Database URL (default: $LLM_EVAL_DATABASE_URL)")
]


def _repo(db: str | None, settings: Settings) -> Repository:
    repo = Repository(db or settings.database_url)
    repo.create_schema()
    return repo


def _sum_known(*values: float | None) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.1f}%"


def _print_run(report: RunReport) -> None:
    scorers = sorted({s for c in report.summary.cells.values() for s in c.scorers})
    table = Table(title=f"{report.suite_name} · {report.id}", title_justify="left")
    table.add_column("prompt/model")
    for s in scorers:
        table.add_column(s, justify="right")
    table.add_column("pass", justify="right")
    repeated = report.summary.repeats > 1
    if repeated:
        table.add_column(f"pass^{report.summary.repeats}", justify="right")
        table.add_column("flaky", justify="right")
    table.add_column("errors", justify="right")
    table.add_column("p50 ms", justify="right")
    table.add_column("cost", justify="right")
    for key, cell in report.summary.cells.items():
        extra = [_pct(cell.pass_all_rate), str(len(cell.flaky_cases))] if repeated else []
        table.add_row(
            key,
            *[_pct(cell.scorers[s].mean) if s in cell.scorers else "-" for s in scorers],
            _pct(cell.pass_rate),
            *extra,
            str(cell.n_errors),
            "-" if cell.latency_p50_ms is None else f"{cell.latency_p50_ms:.0f}",
            usd(_sum_known(cell.cost_usd, cell.judge_cost_usd)),
        )
    console.print(table)
    summary = report.summary
    line = (
        f"overall [bold]{_pct(summary.overall)}[/], pass rate "
        f"[bold]{_pct(summary.pass_rate)}[/], {report.duration_s or 0:.1f}s"
    )
    if summary.repeats > 1:
        line += f", {summary.repeats} repeats per case, {summary.n_flaky} flaky"
    if summary.cost_usd is not None:
        line += f", est. cost [bold]{usd(summary.cost_usd)}[/]"
    if summary.n_cached:
        line += f", {summary.n_cached} cached (saved {usd(summary.saved_usd)})"
    console.print(line)
    unpriced = sorted(
        key
        for key, cell in summary.cells.items()
        if cell.cost_usd is None and cell.n_cases > cell.n_errors
    )
    if unpriced:
        err.print(
            "[yellow]no price known for "
            + ", ".join(unpriced)
            + " (add `pricing:` to the model in the suite to track its cost)[/]"
        )


def _print_comparison(cmp: Comparison) -> None:
    table = Table(title=f"vs baseline {cmp.base_id}", title_justify="left")
    for col in ("cell", "scorer", "base", "head", "delta", "95% CI", "status"):
        table.add_column(col, justify="left" if col in {"cell", "scorer", "status"} else "right")
    colors = {"regressed": "red", "below_min": "red", "improved": "green"}
    for d in cmp.scorers:
        ci = "-" if d.ci_low is None else f"[{d.ci_low * 100:+.1f}, {(d.ci_high or 0) * 100:+.1f}]"
        delta = "-" if d.delta is None else f"{d.delta * 100:+.1f}"
        color = colors.get(d.status, "white")
        table.add_row(
            d.cell,
            d.scorer,
            _pct(d.base_mean),
            _pct(d.head_mean),
            delta,
            ci,
            f"[{color}]{d.status}[/]",
        )
    console.print(table)
    c = cmp.counts
    console.print(
        f"cases: {c['regressed_cases']} regressed, {c['fixed_cases']} fixed, "
        f"{c['changed_cases']} changed"
        + (f", {c['flaky_cases']} flaky" if c.get("flaky_cases") else "")
    )
    if cmp.passed:
        console.print("[green]no regressions[/]")
    else:
        for r in cmp.reasons:
            console.print(f"[red]✗ {r}[/]")


def _write_step_summary(markdown: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")


@app.command()
def validate(suite: Annotated[Path, typer.Argument(help="Suite YAML file")]) -> None:
    """Check a suite file without calling any model."""
    try:
        s = load_suite(suite)
    except LLMEvalError as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(2) from None
    n = len(s.prompts) * len(s.models) * len(s.dataset.cases)
    console.print(
        f"[green]ok[/] {s.name}: {len(s.dataset.cases)} cases x {len(s.prompts)} prompts x "
        f"{len(s.models)} models = {n} calls, {len(s.scorers)} scorers (hash {s.config_hash()})"
    )


@app.command()
def run(
    suite: Annotated[Path, typer.Argument(help="Suite YAML file")],
    model: Annotated[
        list[str] | None, typer.Option("--model", "-m", help="Only these model ids")
    ] = None,
    prompt: Annotated[
        list[str] | None, typer.Option("--prompt", "-p", help="Only these prompt ids")
    ] = None,
    db: DbOpt = None,
    no_store: Annotated[
        bool, typer.Option("--no-store", help="Do not write to the database")
    ] = False,
    label: Annotated[str | None, typer.Option(help="Free-form label stored with the run")] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write the run as JSON")
    ] = None,
    baseline: Annotated[
        str,
        typer.Option(help="'auto' (latest stored run), 'none', a run id, or an exported .json"),
    ] = "auto",
    max_drop: Annotated[float | None, typer.Option(help="Override thresholds.max_drop")] = None,
    fail_on_regression: Annotated[
        bool, typer.Option("--fail-on-regression", help="Exit 1 when the gate fails")
    ] = False,
    concurrency: Annotated[int | None, typer.Option(help="Parallel model calls")] = None,
    repeats: Annotated[
        int | None,
        typer.Option(help="Samples per case (overrides the suite's `repeats`)", min=1, max=50),
    ] = None,
    markdown: Annotated[Path | None, typer.Option(help="Write a Markdown report here")] = None,
    cache: Annotated[
        CacheModeOpt | None,
        typer.Option(
            help="Response cache: 'use' replays identical requests, 'refresh' re-calls and "
            "overwrites (default: $LLM_EVAL_CACHE_MODE, else off)"
        ),
    ] = None,
) -> None:
    """Run a suite, store it, compare it with a baseline and optionally gate on regressions."""
    settings = get_settings()
    try:
        s = load_suite(suite).select(models=model, prompts=prompt, repeats=repeats)
    except LLMEvalError as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(2) from None
    cache_mode: CacheMode = cache.value if cache is not None else settings.cache_mode
    needs_db = (
        not no_store
        or cache_mode != "off"
        or (baseline != "none" and not baseline.endswith(".json"))
    )
    repo = _repo(db, settings) if needs_db else None
    store = None if no_store else repo
    sha, branch = git_info(suite.parent)
    total = len(s.prompts) * len(s.models) * len(s.dataset.cases)

    with Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=err,
        transient=True,
    ) as progress:
        task = progress.add_task(s.name, total=total)
        report = asyncio.run(
            execute(
                s,
                repo=store,
                label=label,
                git_sha=sha,
                git_branch=branch,
                concurrency=concurrency or settings.max_concurrency,
                timeout_s=settings.request_timeout_s,
                judge_model=settings.judge_model,
                on_result=lambda done, _t, _r: progress.update(task, completed=done),
                cache_repo=repo,
                cache_mode=cache_mode,
            )
        )
    _print_run(report)
    if output:
        output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"wrote {output}")

    thresholds = s.thresholds
    if max_drop is not None:
        thresholds = thresholds.model_copy(update={"max_drop": max_drop})
    try:
        base = resolve_baseline(
            baseline, suite_name=s.name, head_id=report.id, repo=repo, branch=branch
        )
    except LLMEvalError as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(2) from None
    cmp = compare(base, report, thresholds)
    if base is not None:
        _print_comparison(cmp)
    elif cmp.reasons:
        for r in cmp.reasons:
            console.print(f"[red]✗ {r}[/]")
    else:
        console.print("no baseline to compare against")

    md = run_markdown(report) + "\n" + comparison_markdown(cmp)
    _write_step_summary(md)
    if markdown:
        markdown.write_text(md, encoding="utf-8")
    if fail_on_regression and not cmp.passed:
        raise typer.Exit(1)


def _load(ref: str, repo: Repository | None) -> RunReport:
    path = Path(ref)
    if path.suffix == ".json" or path.is_file():
        return load_report_file(path)
    if repo is None:
        raise LLMEvalError("a run id needs a database")
    return repo.get_run(ref)


@app.command("compare")
def compare_cmd(
    base: Annotated[str, typer.Argument(help="Baseline run id or exported .json")],
    head: Annotated[str, typer.Argument(help="Head run id or exported .json")],
    db: DbOpt = None,
    max_drop: Annotated[float, typer.Option(help="Allowed drop per scorer mean")] = 0.05,
    fail_on_regression: Annotated[bool, typer.Option("--fail-on-regression")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the comparison as JSON")] = False,
) -> None:
    """Compare two stored or exported runs."""
    settings = get_settings()
    try:
        needs_db = not all(Path(r).suffix == ".json" for r in (base, head))
        repo = _repo(db, settings) if needs_db else None
        cmp = compare(_load(base, repo), _load(head, repo), Thresholds(max_drop=max_drop))
    except LLMEvalError as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(2) from None
    if as_json:
        console.print_json(cmp.model_dump_json())
    else:
        _print_comparison(cmp)
    if fail_on_regression and not cmp.passed:
        raise typer.Exit(1)


@app.command()
def runs(
    suite: Annotated[str | None, typer.Option(help="Only this suite")] = None,
    limit: Annotated[int, typer.Option(min=1, max=1000)] = 20,
    db: DbOpt = None,
) -> None:
    """List stored runs, newest first."""
    repo = _repo(db, get_settings())
    table = Table()
    for col in ("id", "suite", "status", "overall", "pass", "branch", "sha", "label"):
        table.add_column(col, no_wrap=col in {"id", "suite", "sha"})
    for r in repo.list_runs(suite, limit=limit):
        table.add_row(
            r.id,
            r.suite_name,
            r.status,
            _pct(r.summary.overall if r.summary.cells else None),
            _pct(r.summary.pass_rate if r.summary.cells else None),
            r.git_branch or "-",
            (r.git_sha or "-")[:8],
            r.label or "",
        )
    console.print(table)


@app.command()
def export(
    run_id: Annotated[str, typer.Argument()],
    output: Annotated[Path, typer.Option("--output", "-o")],
    db: DbOpt = None,
) -> None:
    """Export a stored run (with results) as JSON, e.g. to commit as a CI baseline."""
    repo = _repo(db, get_settings())
    try:
        report = repo.get_run(run_id)
    except LLMEvalError as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(2) from None
    output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"wrote {output} ({len(report.results)} results)")


def _print_calibration(cal: Calibration) -> None:
    kind = "LLM judge" if cal.is_judge else "scorer"
    console.print(
        f"[bold]{cal.scorer}[/] ({kind}): {cal.n_labels} of {cal.n_answers} answers labelled"
    )
    if cal.n_scorer_errors:
        console.print(f"[yellow]{cal.n_scorer_errors} failed gradings left out[/]")
    if not cal.n_labels:
        return
    ci = f" (95% CI {cal.kappa_ci[0]:.2f} to {cal.kappa_ci[1]:.2f})" if cal.kappa_ci else ""
    kappa = "undefined" if cal.kappa is None else f"{cal.kappa:.2f}{ci}, {cal.strength}"
    console.print(f"kappa [bold]{kappa}[/], agreement {_pct(cal.agreement)}")
    console.print(
        f"passes {_pct(cal.false_pass_rate)} of what people fail, "
        f"fails {_pct(cal.false_fail_rate)} of what people pass"
    )
    h = cal.human
    if h is not None:
        who = ", ".join(f"{r.reviewer or 'unnamed'} {r.n_labels}" for r in cal.reviewers)
        ci = f" (95% CI {h.alpha_ci[0]:.2f} to {h.alpha_ci[1]:.2f})" if h.alpha_ci else ""
        alpha = "undefined" if h.alpha is None else f"{h.alpha:.2f}{ci}, {h.strength}"
        console.print(
            f"between people: alpha [bold]{alpha}[/], agreement {_pct(h.agreement)} on "
            f"{h.n_answers} answers with several labels",
        )
        console.print(f"labels by reviewer: {who}", markup=False)
        if h.scorer_at_ceiling:
            console.print(
                f"[yellow]{cal.scorer} agrees with people as well as they agree with each other: "
                "settle the split answers before tuning it[/]"
            )
    if len(cal.cutoffs) > 1:
        table = Table(title="pass mark", title_justify="left")
        for col in ("pass if score >=", "kappa", "agreement", "wrong pass", "wrong fail", ""):
            table.add_column(col, justify="right" if col else "left")
        for c in cal.cutoffs:
            best = cal.suggested_cutoff is not None and c.cutoff == cal.suggested_cutoff.cutoff
            table.add_row(
                f"{c.raw_score} of 5" if c.raw_score else f"{c.cutoff:.3f}",
                "-" if c.kappa is None else f"{c.kappa:.2f}",
                _pct(c.agreement),
                str(c.false_pass),
                str(c.false_fail),
                "current" if c.current else "[green]best[/]" if best else "",
            )
        console.print(table)
    for d in cal.disagreements:
        said = "passed" if d.scorer_passed else "failed"
        human = "pass" if d.human_passed else "fail"
        console.print(f"  {d.case_id} ({d.cell}): {cal.scorer} {said} it, human says {human}")
    for x in cal.split_answers:
        votes = ", ".join(
            f"{v.reviewer or 'unnamed'} {'pass' if v.passed else 'fail'}" for v in x.votes
        )
        console.print(f"  {x.case_id}: people are split ({votes})", markup=False)


@app.command("calibrate")
def calibrate_cmd(
    run: Annotated[str, typer.Argument(help="Run id or exported .json")],
    scorer: Annotated[
        list[str] | None,
        typer.Option("--scorer", "-s", help="Only these scorers (default: every labelled one)"),
    ] = None,
    labels: Annotated[
        list[Path] | None,
        typer.Option(
            help="Read labels from this .jsonl file instead of the database; "
            "repeat it for one file per reviewer"
        ),
    ] = None,
    db: DbOpt = None,
    min_kappa: Annotated[
        float | None,
        typer.Option(help="Exit 1 when a scorer's kappa is lower than this", min=-1, max=1),
    ] = None,
    min_labels: Annotated[
        int, typer.Option(help="Labelled answers --min-kappa needs to count", min=1)
    ] = 20,
    as_json: Annotated[bool, typer.Option("--json", help="Print as JSON")] = False,
) -> None:
    """Measure how well scorers (LLM judges above all) agree with human labels."""
    settings = get_settings()
    try:
        needs_db = not labels or Path(run).suffix != ".json"
        repo = _repo(db, settings) if needs_db else None
        report = _load(run, repo)
        if labels:
            for file in labels:
                if not file.is_file():
                    raise LLMEvalError(f"labels file not found: {file}")
            found = parse_label_files((str(f), f.read_text(encoding="utf-8")) for f in labels)
            found = [x for x in found if x.suite == report.suite_name]
        else:
            assert repo is not None
            found = repo.labels(report.suite_name)
        labelled = {x.scorer for x in found}
        names = scorer or [s for s in run_scorers(report) if s in labelled]
        if not names:
            raise LLMEvalError(f"suite {report.suite_name!r} has no human labels yet")
        cals = [calibrate(report, name, found) for name in names]
    except LLMEvalError as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(2) from None
    if as_json:
        console.print_json(json.dumps([c.model_dump(mode="json") for c in cals]))
    else:
        for cal in cals:
            _print_calibration(cal)
    _write_step_summary(calibration_markdown(cals))
    if min_kappa is None:
        return
    failures = [
        f for c in cals for f in gate_failures(c, min_kappa=min_kappa, min_labels=min_labels)
    ]
    for f in failures:
        err.print(f"[red]✗ {f}[/]")
    if failures:
        raise typer.Exit(1)


labels_app = typer.Typer(help="Move human labels in and out of files.", no_args_is_help=True)
app.add_typer(labels_app, name="labels")


@labels_app.command("export")
def labels_export(
    suite: Annotated[str, typer.Argument(help="Suite name")],
    output: Annotated[Path, typer.Option("--output", "-o")],
    db: DbOpt = None,
) -> None:
    """Write a suite's human labels as JSON Lines, e.g. to commit next to the suite."""
    found = _repo(db, get_settings()).labels(suite)
    if not found:
        err.print(f"[red]suite {suite!r} has no human labels[/]")
        raise typer.Exit(2)
    output.write_text(dump_labels(found), encoding="utf-8")
    console.print(f"wrote {output} ({len(found)} labels)")


@labels_app.command("import")
def labels_import(
    file: Annotated[Path, typer.Argument(help="JSON Lines file from `labels export`")],
    db: DbOpt = None,
) -> None:
    """Load human labels, replacing earlier verdicts by the same reviewer."""
    try:
        if not file.is_file():
            raise LLMEvalError(f"labels file not found: {file}")
        found = parse_labels(file.read_text(encoding="utf-8"), source=str(file))
    except LLMEvalError as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(2) from None
    n = _repo(db, get_settings()).save_labels(found)
    console.print(f"imported {n} label(s)")


cache_app = typer.Typer(help="Inspect or clear the response cache.", no_args_is_help=True)
app.add_typer(cache_app, name="cache")


@cache_app.command("stats")
def cache_stats(db: DbOpt = None) -> None:
    """How many completions are cached and how often they were replayed."""
    st = SqlCompletionCache(_repo(db, get_settings())).stats()
    console.print(f"{st.entries} cached completions, {st.hits} replays")
    if st.oldest and st.newest:
        console.print(f"oldest {st.oldest:%Y-%m-%d %H:%M}, newest {st.newest:%Y-%m-%d %H:%M} UTC")


@cache_app.command("clear")
def cache_clear(
    db: DbOpt = None,
    older_than_days: Annotated[
        float | None, typer.Option(min=0, help="Only entries older than this many days")
    ] = None,
) -> None:
    """Delete cached completions (all, or only old ones)."""
    age = timedelta(days=older_than_days) if older_than_days is not None else None
    n = SqlCompletionCache(_repo(db, get_settings())).clear(older_than=age)
    console.print(f"deleted {n} cached completion(s)")


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
    reload: Annotated[bool, typer.Option()] = False,
) -> None:
    """Serve the REST API (and the built dashboard when LLM_EVAL_WEB_DIST is set)."""
    import uvicorn

    uvicorn.run("llm_eval.api.app:create_app", factory=True, host=host, port=port, reload=reload)


@app.command()
def schema() -> None:
    """Print the suite file JSON Schema (for editor validation)."""
    from llm_eval.suite import Suite

    console.print_json(json.dumps(Suite.model_json_schema(by_alias=True)))


if __name__ == "__main__":  # pragma: no cover
    app()
