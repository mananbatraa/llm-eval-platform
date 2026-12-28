"""Markdown rendering of runs and comparisons (GitHub step summary / PR comments)."""

from __future__ import annotations

from llm_eval.calibration import Calibration
from llm_eval.regression import Comparison
from llm_eval.results import RunReport


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.1f}%"


def _delta(v: float | None) -> str:
    if v is None:
        return "-"
    arrow = "🔻" if v < -1e-9 else ("🔺" if v > 1e-9 else "")
    return f"{arrow}{v * 100:+.1f} pts"


def usd(v: float | None) -> str:
    """Dollar amount with enough precision for sub-cent eval runs."""
    if v is None:
        return "-"
    if v == 0:
        return "$0"
    if v < 0.0001:
        return "<$0.0001"
    return f"${v:.4f}" if v < 1 else f"${v:,.2f}"


def run_markdown(report: RunReport) -> str:
    lines = [
        f"### Eval `{report.suite_name}` · run `{report.id}`",
        "",
        f"Overall **{_pct(report.summary.overall)}**, "
        f"pass rate **{_pct(report.summary.pass_rate)}**"
        f" over {report.summary.n_results} results ({report.summary.n_errors} errors).",
        "",
    ]
    if report.summary.repeats > 1:
        lines += [
            f"Each case sampled **{report.summary.repeats}** times; "
            f"**{report.summary.n_flaky}** flaky case(s) (passed on some repeats, failed on"
            " others).",
            "",
        ]
    if report.summary.cost_usd is not None or report.summary.n_cached:
        cost = f"Estimated cost **{usd(report.summary.cost_usd)}**"
        if report.summary.n_cached:
            cost += (
                f"; {report.summary.n_cached} output(s) replayed from cache"
                f" (saved {usd(report.summary.saved_usd)})"
            )
        lines += [cost + ".", ""]
    scorers = sorted({s for c in report.summary.cells.values() for s in c.scorers})
    lines.append("| cell | " + " | ".join(scorers) + " | pass | p50 ms | cost |")
    lines.append("|---|" + "---|" * (len(scorers) + 3))
    for key, cell in report.summary.cells.items():
        vals = [_pct(cell.scorers[s].mean) if s in cell.scorers else "-" for s in scorers]
        p50 = "-" if cell.latency_p50_ms is None else f"{cell.latency_p50_ms:.0f}"
        spend = _total_cost(cell.cost_usd, cell.judge_cost_usd)
        passed = _pct(cell.pass_rate)
        if cell.pass_all_rate is not None:
            passed += f" (pass^{cell.repeats} {_pct(cell.pass_all_rate)})"
        tail = f" | {passed} | {p50} | {usd(spend)} |"
        lines.append(f"| `{key}` | " + " | ".join(vals) + tail)
    return "\n".join(lines) + "\n"


def _total_cost(*values: float | None) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def comparison_markdown(cmp: Comparison, *, max_cases: int = 10) -> str:
    verdict = "✅ no regressions" if cmp.passed else "❌ regression detected"
    base = f"`{cmp.base_id}`" if cmp.base_id else "no baseline"
    lines = [f"### {verdict}", "", f"Head `{cmp.head_id}` vs {base}.", ""]
    if not cmp.same_config and cmp.base_id:
        lines += ["> The suite changed between these runs; deltas may reflect that.", ""]
    for r in cmp.reasons:
        lines.append(f"- {r}")
    if cmp.reasons:
        lines.append("")
    if cmp.base_cost_usd is not None and cmp.head_cost_usd is not None:
        lines += [f"Cost: {usd(cmp.base_cost_usd)} -> {usd(cmp.head_cost_usd)}.", ""]
    rows = [d for d in cmp.scorers if d.status != "below_min"]
    if rows:
        lines += [
            "| cell | scorer | base | head | Δ | 95% CI | status |",
            "|---|---|---|---|---|---|---|",
        ]
        for d in rows:
            ci = (
                "-"
                if d.ci_low is None or d.ci_high is None
                else f"[{d.ci_low * 100:+.1f}, {d.ci_high * 100:+.1f}]"
            )
            lines.append(
                f"| `{d.cell}` | {d.scorer} | {_pct(d.base_mean)} | {_pct(d.head_mean)} | "
                f"{_delta(d.delta)} | {ci} | {d.status} |"
            )
        lines.append("")
    regressed = [c for c in cmp.cases if c.change == "regressed"]
    if regressed:
        lines.append(
            f"**{len(regressed)} case(s) went from pass to fail**"
            + (f" (first {max_cases})" if len(regressed) > max_cases else "")
            + ":"
        )
        lines.append("")
        for c in regressed[:max_cases]:
            out = (c.head_error or c.head_output or "").strip().replace("\n", " ")
            rate = (
                f" (passed {c.head_pass_rate:.0%} of repeats)"
                if c.head_pass_rate is not None and c.head_flaky
                else ""
            )
            lines.append(f"- `{c.cell}` · `{c.case_id}`{rate}: {out[:160]}")
        lines.append("")
    return "\n".join(lines)


def calibration_markdown(cals: list[Calibration]) -> str:
    lines = [
        "### Scorers vs human labels",
        "",
        "| scorer | labels | kappa | 95% CI | agreement | wrong pass | wrong fail "
        "| people vs people |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cals:
        ci = "-" if c.kappa_ci is None else f"{c.kappa_ci[0]:.2f} to {c.kappa_ci[1]:.2f}"
        kappa = "-" if c.kappa is None else f"{c.kappa:.2f} ({c.strength})"
        people = "-"
        if c.human is not None:
            alpha = "alpha -" if c.human.alpha is None else f"alpha {c.human.alpha:.2f}"
            people = f"{alpha} on {c.human.n_answers}"
        lines.append(
            f"| {c.scorer} | {c.n_labels}/{c.n_answers} | {kappa} | {ci} | {_pct(c.agreement)} "
            f"| {c.confusion.false_pass} | {c.confusion.false_fail} | {people} |"
        )
    return "\n".join(lines) + "\n"
