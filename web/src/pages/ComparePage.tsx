import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { api } from "../api";
import { Badge, Empty, ErrorBox, Loading } from "../components/common";
import { display, pct, pts, usd } from "../format";
import type { CaseChange, CaseDiff, ScorerDiff } from "../types";
import { useApi } from "../useApi";

const CHANGES: CaseChange[] = ["regressed", "fixed", "changed", "same", "new", "missing"];

export function ComparePage() {
  const [params, setParams] = useSearchParams();
  const base = params.get("base") ?? "";
  const head = params.get("head") ?? "";
  const maxDrop = Number(params.get("max_drop") ?? "0.05");
  const cmp = useApi(base && head ? `cmp:${base}:${head}:${maxDrop}` : null, (s) => api.compare(base, head, maxDrop, s));
  const [show, setShow] = useState<CaseChange[]>(["regressed", "fixed", "changed"]);

  const cases = useMemo(() => (cmp.data?.cases ?? []).filter((c) => show.includes(c.change)), [cmp.data, show]);

  if (!base || !head) return <Empty>Pick two runs on a suite page to compare them.</Empty>;
  const c = cmp.data;

  return (
    <>
      <header className="page-head">
        <p className="crumbs">
          <Link to="/">Suites</Link> / {c && <Link to={`/suites/${encodeURIComponent(c.suite_name)}`}>{c.suite_name}</Link>} /
        </p>
        <h1>Compare runs</h1>
        <p>
          base <Link className="mono" to={`/runs/${encodeURIComponent(base)}`}>{base}</Link> → head{" "}
          <Link className="mono" to={`/runs/${encodeURIComponent(head)}`}>{head}</Link>
          <button
            type="button"
            className="link"
            onClick={() => setParams({ base: head, head: base, max_drop: String(maxDrop) })}
          >
            swap
          </button>
        </p>
      </header>
      {cmp.error && <ErrorBox error={cmp.error} />}
      {cmp.loading && !c && <Loading />}
      {c && (
        <>
          <section className={`verdict ${c.passed ? "ok" : "bad"}`} role="status">
            <strong>{c.passed ? "✓ No regressions" : "✕ Regression detected"}</strong>
            <span>
              {c.counts.regressed_cases} case(s) went pass → fail, {c.counts.fixed_cases} fail → pass,{" "}
              {c.counts.changed_cases} changed
              {!!c.counts.flaky_cases && `, ${c.counts.flaky_cases} flaky in head`}.
            </span>
            <label className="small">
              allowed drop
              <input
                type="number"
                min={0}
                max={1}
                step={0.01}
                value={maxDrop}
                onChange={(e) => setParams({ base, head, max_drop: e.target.value })}
                aria-label="allowed drop"
              />
            </label>
            {(c.base_cost_usd != null || c.head_cost_usd != null) && (
              <p className="small">
                Estimated cost {usd(c.base_cost_usd)} → {usd(c.head_cost_usd)}
                {c.over_budget && <strong className="neg"> (over budget)</strong>}
              </p>
            )}
            {!c.same_config && <p className="small">The suite config changed between these runs, so deltas can reflect that.</p>}
            {c.reasons.length > 0 && (
              <ul className="small">
                {c.reasons.map((r) => (
                  <li key={r}>{r}</li>
                ))}
              </ul>
            )}
          </section>

          <section className="panel">
            <h2>Score changes</h2>
            {c.scorers.length === 0 ? (
              <Empty>These runs share no prompt/model cells.</Empty>
            ) : (
              <ScorerDiffTable rows={c.scorers} />
            )}
          </section>

          <section className="panel">
            <div className="toolbar">
              <h2>Cases side by side</h2>
              <fieldset className="chips">
                <legend className="sr-only">Show changes</legend>
                {CHANGES.map((ch) => (
                  <label key={ch} className="check">
                    <input
                      type="checkbox"
                      checked={show.includes(ch)}
                      onChange={(e) => setShow((cur) => (e.target.checked ? [...cur, ch] : cur.filter((x) => x !== ch)))}
                    />
                    {ch} ({c.cases.filter((x) => x.change === ch).length})
                  </label>
                ))}
              </fieldset>
            </div>
            {cases.length === 0 && <Empty>No cases with the selected kinds of change.</Empty>}
            <ul className="results">
              {cases.map((d) => (
                <CaseDiffRow key={`${d.cell}/${d.case_id}`} d={d} />
              ))}
            </ul>
          </section>
        </>
      )}
    </>
  );
}

export function ScorerDiffTable({ rows }: { rows: ScorerDiff[] }) {
  return (
    <div className="table-wrap">
      <table className="data" aria-label="score changes">
        <thead>
          <tr>
            <th>cell</th>
            <th>scorer</th>
            <th className="num">base</th>
            <th className="num">head</th>
            <th className="num">Δ</th>
            <th>95% CI of Δ (paired bootstrap)</th>
            <th>status</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((d) => (
            <tr key={`${d.cell}/${d.scorer}/${d.status}`}>
              <td className="mono">
                {d.cell}
                {d.base_cell && d.base_cell !== d.cell && <span className="muted small"> vs {d.base_cell}</span>}
              </td>
              <td>{d.scorer}</td>
              <td className="num">{pct(d.base_mean)}</td>
              <td className="num">{pct(d.head_mean)}</td>
              <td className={`num delta ${d.delta === null ? "" : d.delta < -1e-9 ? "neg" : d.delta > 1e-9 ? "pos" : ""}`}>
                {pts(d.delta)}
              </td>
              <td>
                <CiBar low={d.ci_low} high={d.ci_high} delta={d.delta} />
              </td>
              <td>
                <Badge status={d.status} />
                {d.status === "below_min" && d.min_score !== null && <span className="small"> floor {pct(d.min_score)}</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Interval on a −100..+100 pts axis with a zero line; text carries the numbers. */
export function CiBar({ low, high, delta }: { low: number | null; high: number | null; delta: number | null }) {
  if (low === null || high === null) return <span className="muted">–</span>;
  const x = (v: number) => `${((v + 1) / 2) * 100}%`;
  return (
    <span className="ci">
      <span className="ci-track" aria-hidden="true">
        <span className="ci-zero" />
        <span className="ci-range" style={{ left: x(low), width: `${((high - low) / 2) * 100}%` }} />
        {delta !== null && <span className="ci-point" style={{ left: x(delta) }} />}
      </span>
      <span className="small num">
        [{(low * 100).toFixed(1)}, {(high * 100).toFixed(1)}]
      </span>
    </span>
  );
}

function CaseDiffRow({ d }: { d: CaseDiff }) {
  return (
    <li className="result">
      <details open={d.change === "regressed"}>
        <summary>
          <Badge status={d.change} />
          <span className="mono">{d.case_id}</span>
          {d.head_flaky && (
            <span className="tag" title="Passed on some samples and failed on others">
              flaky
            </span>
          )}
          <span className="muted mono small">{d.cell}</span>
          <span className="grow small">
            {Object.entries(d.scorer_deltas)
              .map(([k, v]) => `${k} ${pts(v)}`)
              .join(", ")}
          </span>
          <span className="num small">
            {pct(d.base_overall)} → {pct(d.head_overall)}
          </span>
          {samplesPassed(d) && <span className="muted small">{samplesPassed(d)}</span>}
        </summary>
        <div className="pair">
          <div>
            <h3>Base</h3>
            {d.base_error ? <div className="error-box">{d.base_error}</div> : <pre>{display(d.base_output) || "—"}</pre>}
          </div>
          <div>
            <h3>Head</h3>
            {d.head_error ? <div className="error-box">{d.head_error}</div> : <pre>{display(d.head_output) || "—"}</pre>}
          </div>
        </div>
      </details>
    </li>
  );
}

/** "passed 3/3 → 1/3 samples"-style hint, only when the runs sampled cases more than once. */
function samplesPassed(d: CaseDiff): string | null {
  const b = d.base_pass_rate;
  const h = d.head_pass_rate;
  const partial = (v: number | null | undefined) => v != null && v > 0 && v < 1;
  if (!partial(b) && !partial(h)) return null;
  return `samples passed ${pct(b ?? null)} → ${pct(h ?? null)}`;
}
