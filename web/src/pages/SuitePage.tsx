import { useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { api } from "../api";
import { Badge, Empty, ErrorBox, Loading, ScoreBar } from "../components/common";
import { TrendChart } from "../components/TrendChart";
import { ms, pct, shortSha, usd, when } from "../format";
import { buildSeries, type Metric, metricLabel, scorerNames } from "../trend";
import { useApi } from "../useApi";

export function SuitePage() {
  const { name = "" } = useParams();
  const navigate = useNavigate();
  const [metric, setMetric] = useState<Metric>("overall");
  const [picked, setPicked] = useState<string[]>([]);
  const runs = useApi(`runs:${name}`, (s) => api.runs({ suite: name, limit: 100 }, s), {
    ms: 2000,
    while: (rs) => rs.some((r) => r.status === "running"),
  });
  // re-fetch the trend whenever another run completes
  const completed = runs.data?.filter((r) => r.status === "completed").length ?? 0;
  const trend = useApi(`trend:${name}:${completed}`, (s) => api.trend(name, s));

  const points = useMemo(() => trend.data ?? [], [trend.data]);
  const series = useMemo(() => buildSeries(points, metric), [points, metric]);
  const scorers = useMemo(() => scorerNames(points), [points]);

  const toggle = (id: string) =>
    setPicked((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur.slice(-1), id]));

  const compare = () => {
    if (!runs.data || picked.length !== 2) return;
    // base = the older of the two
    const order = runs.data.map((r) => r.id);
    const [head, base] = [...picked].sort((a, b) => order.indexOf(a) - order.indexOf(b));
    navigate(`/compare?base=${encodeURIComponent(base!)}&head=${encodeURIComponent(head!)}`);
  };

  return (
    <>
      <header className="page-head">
        <p className="crumbs">
          <Link to="/">Suites</Link> /
        </p>
        <h1>{name}</h1>
      </header>

      <section className="panel">
        <div className="toolbar">
          <label>
            Metric
            <select value={metric} onChange={(e) => setMetric(e.target.value as Metric)} aria-label="Metric">
              <option value="overall">Weighted score</option>
              <option value="pass_rate">Pass rate</option>
              {scorers.map((s) => (
                <option key={s} value={`scorer:${s}`}>
                  {s}
                </option>
              ))}
            </select>
          </label>
        </div>
        {trend.error && <ErrorBox error={trend.error} />}
        {trend.loading && !trend.data && <Loading />}
        {trend.data && (
          <TrendChart
            title={`${metricLabel(metric)} per prompt/model, oldest to newest`}
            runs={points.map((p) => ({
              id: p.run_id,
              label: `${p.run_id}${p.label ? ` · ${p.label}` : ""}`,
              sublabel: p.git_sha ? shortSha(p.git_sha) : new Date(p.created_at).toLocaleDateString(),
            }))}
            series={series}
            onSelectRun={(id) => navigate(`/runs/${encodeURIComponent(id)}`)}
          />
        )}
      </section>

      <section className="panel">
        <div className="toolbar">
          <h2>Runs</h2>
          <button type="button" className="primary" disabled={picked.length !== 2} onClick={compare}>
            Compare selected ({picked.length}/2)
          </button>
        </div>
        {runs.error && <ErrorBox error={runs.error} />}
        {runs.data?.length === 0 && <Empty>No runs.</Empty>}
        {runs.data && runs.data.length > 0 && (
          <div className="table-wrap">
            <table className="data" aria-label="runs">
              <thead>
                <tr>
                  <th aria-label="select" />
                  <th>run</th>
                  <th>status</th>
                  <th>score</th>
                  <th className="num">pass</th>
                  <th>cells</th>
                  <th>branch</th>
                  <th>sha</th>
                  <th>label</th>
                  <th className="num">cost</th>
                  <th className="num">duration</th>
                  <th>when</th>
                </tr>
              </thead>
              <tbody>
                {runs.data.map((r) => (
                  <tr key={r.id} className={picked.includes(r.id) ? "selected" : undefined}>
                    <td>
                      <input
                        type="checkbox"
                        aria-label={`select ${r.id}`}
                        checked={picked.includes(r.id)}
                        disabled={r.status !== "completed"}
                        onChange={() => toggle(r.id)}
                      />
                    </td>
                    <td>
                      <Link to={`/runs/${encodeURIComponent(r.id)}`} className="mono">
                        {r.id}
                      </Link>
                    </td>
                    <td>
                      <Badge status={r.status} />
                    </td>
                    <td>{r.status === "completed" ? <ScoreBar value={r.summary.overall} /> : "–"}</td>
                    <td className="num">{r.status === "completed" ? pct(r.summary.pass_rate) : "–"}</td>
                    <td className="small">{Object.keys(r.summary.cells).join(", ") || "–"}</td>
                    <td>{r.git_branch ?? "–"}</td>
                    <td className="mono">{shortSha(r.git_sha)}</td>
                    <td>{r.label ?? ""}</td>
                    <td className="num">{usd(r.summary.cost_usd)}</td>
                    <td className="num">{r.duration_s === null ? "–" : ms(r.duration_s * 1000)}</td>
                    <td>{when(r.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
