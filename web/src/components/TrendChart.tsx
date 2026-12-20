import { useId, useMemo, useState } from "react";
import { pct, shortSha } from "../format";

export interface Series {
  key: string;
  label: string;
  values: (number | null)[];
}

export interface TrendChartProps {
  /** x-axis labels, one per run, oldest first */
  runs: { id: string; label: string; sublabel?: string }[];
  series: Series[];
  title: string;
  onSelectRun?: (runId: string) => void;
}

/** Categorical slots in fixed order (validated reference palette); never cycled. */
export const SERIES_COLORS = [
  "var(--series-1)",
  "var(--series-2)",
  "var(--series-3)",
  "var(--series-4)",
  "var(--series-5)",
  "var(--series-6)",
  "var(--series-7)",
  "var(--series-8)",
];
export const MAX_SERIES = SERIES_COLORS.length;

const W = 720;
const H = 240;
const PAD = { top: 12, right: 16, bottom: 28, left: 44 };

export function xFor(i: number, n: number): number {
  const inner = W - PAD.left - PAD.right;
  return n <= 1 ? PAD.left + inner / 2 : PAD.left + (i * inner) / (n - 1);
}

export function yFor(v: number): number {
  return PAD.top + (1 - v) * (H - PAD.top - PAD.bottom);
}

/** SVG path for one series; gaps (null) split the line. */
export function linePath(values: (number | null)[]): string {
  let d = "";
  let pen = false;
  values.forEach((v, i) => {
    if (v === null) {
      pen = false;
      return;
    }
    d += `${pen ? "L" : "M"}${xFor(i, values.length).toFixed(1)},${yFor(v).toFixed(1)}`;
    pen = true;
  });
  return d;
}

export function TrendChart({ runs, series, title, onSelectRun }: TrendChartProps) {
  const [hover, setHover] = useState<number | null>(null);
  const [asTable, setAsTable] = useState(false);
  const titleId = useId();
  const shown = useMemo(() => series.slice(0, MAX_SERIES), [series]);
  const n = runs.length;

  if (!n || !shown.length) return <p className="muted">No completed runs to chart yet.</p>;

  const onMove = (e: React.PointerEvent<SVGRectElement>) => {
    const svg = e.currentTarget.ownerSVGElement;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * W;
    let best = 0;
    for (let i = 1; i < n; i++) if (Math.abs(xFor(i, n) - x) < Math.abs(xFor(best, n) - x)) best = i;
    setHover(best);
  };

  return (
    <figure className="chart" aria-labelledby={titleId}>
      <figcaption className="chart-head">
        <span id={titleId} className="chart-title">
          {title}
        </span>
        <button type="button" className="link" onClick={() => setAsTable((t) => !t)}>
          {asTable ? "Show chart" : "Show table"}
        </button>
      </figcaption>

      {shown.length > 1 && (
        <ul className="legend" aria-label="Series">
          {shown.map((s, i) => (
            <li key={s.key}>
              <span className="swatch" style={{ background: SERIES_COLORS[i] }} aria-hidden="true" />
              {s.label}
            </li>
          ))}
          {series.length > MAX_SERIES && <li className="muted">+{series.length - MAX_SERIES} more (see table)</li>}
        </ul>
      )}

      {asTable ? (
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th>run</th>
                {series.map((s) => (
                  <th key={s.key} className="num">
                    {s.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {runs.map((r, i) => (
                <tr key={r.id}>
                  <td>{r.label}</td>
                  {series.map((s) => (
                    <td key={s.key} className="num">
                      {pct(s.values[i])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="chart-area">
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title} data-testid="trend-svg">
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <g key={t}>
                <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={yFor(t)} y2={yFor(t)} />
                <text className="axis" x={PAD.left - 8} y={yFor(t) + 4} textAnchor="end">
                  {t * 100}%
                </text>
              </g>
            ))}
            {runs.map((r, i) =>
              n <= 12 || i % Math.ceil(n / 12) === 0 ? (
                <text key={r.id} className="axis" x={xFor(i, n)} y={H - 8} textAnchor="middle">
                  {r.sublabel ?? shortSha(r.id)}
                </text>
              ) : null,
            )}
            {hover !== null && (
              <line className="crosshair" x1={xFor(hover, n)} x2={xFor(hover, n)} y1={PAD.top} y2={H - PAD.bottom} />
            )}
            {shown.map((s, si) => (
              <g key={s.key} style={{ color: SERIES_COLORS[si] }}>
                <path className="line" d={linePath(s.values)} />
                {s.values.map((v, i) =>
                  v === null ? null : (
                    <circle
                      key={i}
                      className={`dot${hover === i ? " active" : ""}`}
                      cx={xFor(i, n)}
                      cy={yFor(v)}
                      r={hover === i ? 5 : n > 30 ? 0 : 3.5}
                    />
                  ),
                )}
              </g>
            ))}
            <rect
              className="hit"
              x={PAD.left - 10}
              y={0}
              width={W - PAD.left - PAD.right + 20}
              height={H}
              onPointerMove={onMove}
              onPointerLeave={() => setHover(null)}
              onClick={() => hover !== null && onSelectRun?.(runs[hover]!.id)}
            />
          </svg>
          {hover !== null && (
            <div
              className="tooltip"
              role="tooltip"
              style={{ left: `${(xFor(hover, n) / W) * 100}%` }}
              data-testid="trend-tooltip"
            >
              <div className="tooltip-title">{runs[hover]!.label}</div>
              {shown.map((s, si) => (
                <div key={s.key} className="tooltip-row">
                  <span className="swatch" style={{ background: SERIES_COLORS[si] }} aria-hidden="true" />
                  <span>{s.label}</span>
                  <span className="num">{pct(s.values[hover])}</span>
                </div>
              ))}
              {onSelectRun && <div className="muted small">click to open run</div>}
            </div>
          )}
        </div>
      )}
    </figure>
  );
}
