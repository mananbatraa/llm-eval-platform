"""Markdown rendering of runs and comparisons (GitHub step summary / PR comments)."""

from __future__ import annotations

from llm_eval.regression import Comparison
from llm_eval.results import RunReport


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.1f}%"


def _delta(v: float | None) -> str:
    if v is None:
        return "-"
    arrow = "🔻" if v < -1e-9 else ("🔺" if v > 1e-9 else "")
    return f"{arrow}{v * 100:+.1f} pts"


def run_markdown(report: RunReport) -> str:
    lines = [
        f"### Eval `{report.suite_name}` · run `{report.id}`",
        "",
        f"Overall **{_pct(report.summary.overall)}**, "
        f"pass rate **{_pct(report.summary.pass_rate)}**"
        f" over {report.summary.n_results} results ({report.summary.n_errors} errors).",
        "",
    ]
    scorers = sorted({s for c in report.summary.cells.values() for s in c.scorers})
    lines.append("| cell | " + " | ".join(scorers) + " | pass | p50 ms |")
    lines.append("|---|" + "---|" * (len(scorers) + 2))
    for key, cell in report.summary.cells.items():
        vals = [_pct(cell.scorers[s].mean) if s in cell.scorers else "-" for s in scorers]
        p50 = "-" if cell.latency_p50_ms is None else f"{cell.latency_p50_ms:.0f}"
        lines.append(f"| `{key}` | " + " | ".join(vals) + f" | {_pct(cell.pass_rate)} | {p50} |")
    return "\n".join(lines) + "\n"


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
            lines.append(f"- `{c.cell}` · `{c.case_id}`: {out[:160]}")
        lines.append("")
    return "\n".join(lines)
