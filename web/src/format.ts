export const pct = (v: number | null | undefined, digits = 1): string =>
  v === null || v === undefined || Number.isNaN(v) ? "–" : `${(v * 100).toFixed(digits)}%`;

export const pts = (v: number | null | undefined): string => {
  if (v === null || v === undefined) return "–";
  const p = v * 100;
  const sign = p > 0.05 ? "+" : p < -0.05 ? "−" : "±";
  return `${sign}${Math.abs(p).toFixed(1)} pts`;
};

export const ms = (v: number | null | undefined): string =>
  v === null || v === undefined ? "–" : v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`;

export const shortSha = (sha: string | null | undefined): string => (sha ? sha.slice(0, 7) : "–");

export function when(iso: string | null | undefined, now: Date = new Date()): string {
  if (!iso) return "–";
  const t = new Date(iso);
  const s = Math.round((now.getTime() - t.getTime()) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return t.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

export const display = (v: unknown): string =>
  v === null || v === undefined ? "" : typeof v === "string" ? v : JSON.stringify(v, null, 2);
