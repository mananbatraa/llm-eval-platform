import type { Series } from "./components/TrendChart";
import type { TrendPoint } from "./types";

export type Metric = "overall" | "pass_rate" | `scorer:${string}`;

export function scorerNames(points: TrendPoint[]): string[] {
  const names = new Set<string>();
  for (const p of points) for (const c of Object.values(p.cells)) for (const s of Object.keys(c.scorers)) names.add(s);
  return [...names].sort();
}

/** One series per prompt/model cell, in a stable (sorted) order so colours follow the cell. */
export function buildSeries(points: TrendPoint[], metric: Metric): Series[] {
  const cells = [...new Set(points.flatMap((p) => Object.keys(p.cells)))].sort();
  return cells.map((cell) => ({
    key: cell,
    label: cell,
    values: points.map((p) => {
      const c = p.cells[cell];
      if (!c) return null;
      if (metric === "overall") return c.overall;
      if (metric === "pass_rate") return c.pass_rate;
      return c.scorers[metric.slice("scorer:".length)]?.mean ?? null;
    }),
  }));
}

export function metricLabel(metric: Metric): string {
  if (metric === "overall") return "Weighted score";
  if (metric === "pass_rate") return "Pass rate";
  return `Scorer “${metric.slice(7)}” mean`;
}
