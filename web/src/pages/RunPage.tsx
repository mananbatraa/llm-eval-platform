import { useMemo, useState } from "react";
import { Link, useParams } from "react-router";
import { api } from "../api";
import { Badge, Empty, ErrorBox, Loading, ScoreBar } from "../components/common";
import { display, ms, pct, shortSha, sumKnown, usd, when } from "../format";
import type { CaseResult, Run } from "../types";
import { useApi } from "../useApi";

export function RunPage() {
  const { id = "" } = useParams();
  const run = useApi(`run:${id}`, (s) => api.run(id, s), { ms: 1500, while: (r) => r.status === "running" });
  const r = run.data;

  return (
    <>
      <header className="page-head">
        <p className="crumbs">
          <Link to="/">Suites</Link> /{" "}
          {r && <Link to={`/suites/${encodeURIComponent(r.suite_name)}`}>{r.suite_name}</Link>} /
        </p>
        <h1 className="mono">{id}</h1>
        {r && <RunMeta run={r} />}
      </header>
      {run.error && <ErrorBox error={run.error} />}
      {run.loading && !r && <Loading />}
      {r?.status === "failed" && <div className="error-box">Run failed: {r.error}</div>}
      {r?.status === "running" && <p className="muted" role="status">Running… this page refreshes itself.</p>}
      {r?.status === "completed" && (
        <>
          <CellTable run={r} />
          <div className="actions">
            <PreviousRunLink run={r} />
            <Link className="button secondary" to={`/runs/${encodeURIComponent(r.id)}/review`}>
              Check scorers against people
            </Link>
          </div>
          <Results run={r} />
        </>
      )}
    </>
  );
}

function RunMeta({ run }: { run: Run }) {
  return (
    <dl className="meta">
      <dt>status</dt>
      <dd>
        <Badge status={run.status} />
      </dd>
      <dt>branch</dt>
      <dd>{run.git_branch ?? "–"}</dd>
      <dt>commit</dt>
      <dd className="mono">{shortSha(run.git_sha)}</dd>
      {run.label && (
        <>
          <dt>label</dt>
          <dd>{run.label}</dd>
        </>
      )}
      <dt>started</dt>
      <dd>{when(run.created_at)}</dd>
      <dt>duration</dt>
      <dd>{run.duration_s === null ? "–" : ms(run.duration_s * 1000)}</dd>
      <dt>est. cost</dt>
      <dd>
        {usd(run.summary.cost_usd)}
        {!!run.summary.n_cached && (
          <span className="muted small">
            {" "}
            ({run.summary.n_cached} cached, saved {usd(run.summary.saved_usd)})
          </span>
        )}
      </dd>
      {(run.summary.repeats ?? 1) > 1 && (
        <>
          <dt>samples</dt>
          <dd>
            {run.summary.repeats} per case, {run.summary.n_flaky ?? 0} flaky
          </dd>
        </>
      )}
      <dt>config</dt>
      <dd className="mono">{run.suite_hash}</dd>
    </dl>
  );
}

function CellTable({ run }: { run: Run }) {
  const cells = Object.entries(run.summary.cells);
  const scorers = [...new Set(cells.flatMap(([, c]) => Object.keys(c.scorers)))].sort();
  const repeats = run.summary.repeats ?? 1;
  return (
    <section className="panel">
      <h2>
        Scores <span className="muted small">weighted overall {pct(run.summary.overall)}, pass rate {pct(run.summary.pass_rate)}</span>
      </h2>
      <div className="table-wrap">
        <table className="data" aria-label="scores per prompt and model">
          <thead>
            <tr>
              <th>prompt / model</th>
              <th>overall</th>
              {scorers.map((s) => (
                <th key={s}>
                  {s}
                  {run.weights[s] !== undefined && run.weights[s] !== 1 && <span className="muted small"> ×{run.weights[s]}</span>}
                </th>
              ))}
              <th className="num">pass</th>
              {repeats > 1 && (
                <>
                  <th className="num" title={`Share of cases that passed on all ${repeats} samples`}>
                    pass^{repeats}
                  </th>
                  <th className="num" title="Cases that passed on some samples and failed on others">
                    flaky
                  </th>
                </>
              )}
              <th className="num">errors</th>
              <th className="num">p50</th>
              <th className="num">p95</th>
              <th className="num">tokens in/out</th>
              <th className="num">cost</th>
            </tr>
          </thead>
          <tbody>
            {cells.map(([key, c]) => (
              <tr key={key}>
                <td className="mono">{key}</td>
                <td>
                  <ScoreBar value={c.overall} />
                </td>
                {scorers.map((s) => (
                  <td key={s} title={c.scorers[s] ? `pass rate ${pct(c.scorers[s].pass_rate)}, n=${c.scorers[s].n}` : undefined}>
                    {c.scorers[s] ? <ScoreBar value={c.scorers[s].mean} /> : "–"}
                  </td>
                ))}
                <td className="num">{pct(c.pass_rate)}</td>
                {repeats > 1 && (
                  <>
                    <td className="num">{pct(c.pass_all_rate)}</td>
                    <td className="num" title={c.flaky_cases?.join(", ") || undefined}>
                      {c.flaky_cases?.length ?? 0}
                    </td>
                  </>
                )}
                <td className="num">{c.n_errors}</td>
                <td className="num">{ms(c.latency_p50_ms)}</td>
                <td className="num">{ms(c.latency_p95_ms)}</td>
                <td className="num">
                  {c.input_tokens.toLocaleString()} / {c.output_tokens.toLocaleString()}
                </td>
                <td className="num" title={costTitle(c.cost_usd, c.judge_cost_usd, c.n_cached ?? 0, c.saved_usd)}>
                  {usd(sumKnown(c.cost_usd, c.judge_cost_usd))}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function costTitle(
  model: number | null | undefined,
  judge: number | null | undefined,
  cached: number,
  saved: number | null | undefined,
): string {
  const parts = [`model ${usd(model)}`, `judge ${usd(judge)}`];
  if (cached) parts.push(`${cached} cached, saved ${usd(saved)}`);
  return parts.join(" · ");
}

function PreviousRunLink({ run }: { run: Run }) {
  const runs = useApi(`prev:${run.suite_name}`, (s) => api.runs({ suite: run.suite_name, limit: 200 }, s));
  const prev = useMemo(() => {
    const list = runs.data ?? [];
    const idx = list.findIndex((r) => r.id === run.id);
    return idx < 0 ? undefined : list.slice(idx + 1).find((r) => r.status === "completed");
  }, [runs.data, run.id]);
  if (!prev) return null;
  return (
    <Link className="button" to={`/compare?base=${encodeURIComponent(prev.id)}&head=${encodeURIComponent(run.id)}`}>
      Compare with previous run ({prev.id})
    </Link>
  );
}

const PAGE = 50;

function Results({ run }: { run: Run }) {
  const [cell, setCell] = useState("");
  const [outcome, setOutcome] = useState("");
  const [q, setQ] = useState("");
  const [page, setPage] = useState(0);
  const params = { cell, outcome, q, limit: PAGE, offset: page * PAGE };
  const results = useApi(`results:${run.id}:${JSON.stringify(params)}`, (s) => api.results(run.id, params, s));
  const total = results.data?.total ?? 0;

  return (
    <section className="panel">
      <div className="toolbar">
        <h2>Results</h2>
        <label>
          Cell
          <select value={cell} onChange={(e) => (setCell(e.target.value), setPage(0))} aria-label="Cell">
            <option value="">all</option>
            {Object.keys(run.summary.cells).map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </label>
        <label>
          Outcome
          <select value={outcome} onChange={(e) => (setOutcome(e.target.value), setPage(0))} aria-label="Outcome">
            <option value="">all</option>
            <option value="failed">failed</option>
            <option value="passed">passed</option>
            <option value="error">errors</option>
            {(run.summary.repeats ?? 1) > 1 && <option value="flaky">flaky cases</option>}
          </select>
        </label>
        <label>
          Search
          <input type="search" value={q} onChange={(e) => (setQ(e.target.value), setPage(0))} placeholder="case id or output" />
        </label>
        <span className="muted small">{total} results</span>
      </div>
      {results.error && <ErrorBox error={results.error} />}
      {results.data?.items.length === 0 && <Empty>No results match.</Empty>}
      <ul className="results">
        {results.data?.items.map((r) => (
          <ResultRow key={`${r.prompt_id}/${r.model_id}/${r.case_id}/${r.repeat ?? 0}`} r={r} repeats={run.summary.repeats ?? 1} />
        ))}
      </ul>
      {total > PAGE && (
        <div className="pager">
          <button type="button" disabled={page === 0} onClick={() => setPage((p) => p - 1)}>
            Previous
          </button>
          <span className="muted small">
            page {page + 1} of {Math.ceil(total / PAGE)}
          </span>
          <button type="button" disabled={(page + 1) * PAGE >= total} onClick={() => setPage((p) => p + 1)}>
            Next
          </button>
        </div>
      )}
    </section>
  );
}

function ResultRow({ r, repeats }: { r: CaseResult; repeats: number }) {
  return (
    <li className="result">
      <details>
        <summary>
          <Badge status={r.error ? "failed" : r.passed_all ? "completed" : "regressed"}>
            {r.error ? "error" : r.passed_all ? "pass" : "fail"}
          </Badge>
          <span className="mono">{r.case_id}</span>
          {repeats > 1 && (
            <span className="tag" title={`Sample ${(r.repeat ?? 0) + 1} of ${repeats}`}>
              #{(r.repeat ?? 0) + 1}
            </span>
          )}
          {r.cached && (
            <span className="tag" title="Output replayed from the response cache">
              cached
            </span>
          )}
          <span className="muted mono small">
            {r.prompt_id}/{r.model_id}
          </span>
          <span className="grow ellipsis">{r.error ?? r.output}</span>
          <ScoreBar value={r.overall_score} />
        </summary>
        <div className="result-body">
          <div className="pair">
            <div>
              <h3>Prompt</h3>
              <pre>{r.rendered_prompt}</pre>
            </div>
            <div>
              <h3>Expected</h3>
              <pre>{display(r.expected) || <span className="muted">none</span>}</pre>
            </div>
          </div>
          <h3>Output</h3>
          {r.error ? <div className="error-box">{r.error}</div> : <pre>{r.output}</pre>}
          <table className="data compact">
            <thead>
              <tr>
                <th>scorer</th>
                <th>score</th>
                <th>verdict</th>
                <th>reason</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(r.scores).map(([k, s]) => (
                <tr key={k}>
                  <td>{k}</td>
                  <td>
                    <ScoreBar value={s.value} />
                  </td>
                  <td>
                    <Badge status={s.passed ? "completed" : "regressed"}>{s.passed ? "pass" : "fail"}</Badge>
                  </td>
                  <td className="reason">{s.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            latency {ms(r.latency_ms)}
            {r.cached && " (original call)"} · tokens {r.input_tokens ?? "–"} in / {r.output_tokens ?? "–"} out · cost{" "}
            {usd(r.cached ? 0 : r.cost_usd)}
            {r.judge_cost_usd != null && ` + judge ${usd(r.judge_cost_usd)}`}
          </p>
        </div>
      </details>
    </li>
  );
}
