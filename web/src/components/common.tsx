import type { ReactNode } from "react";
import { pct } from "../format";

export function Loading({ what = "Loading" }: { what?: string }) {
  return (
    <p className="muted" role="status">
      {what}…
    </p>
  );
}

export function ErrorBox({ error }: { error: Error }) {
  return (
    <div className="error-box" role="alert">
      <strong>Something went wrong.</strong> {error.message}
    </div>
  );
}

const STATUS_ICON: Record<string, string> = {
  completed: "✓",
  running: "◌",
  failed: "✕",
  regressed: "▼",
  below_min: "▼",
  improved: "▲",
  fixed: "▲",
  unchanged: "＝",
  same: "＝",
  changed: "~",
  new: "+",
  missing: "−",
};

const STATUS_TONE: Record<string, string> = {
  completed: "good",
  improved: "good",
  fixed: "good",
  running: "info",
  failed: "critical",
  regressed: "critical",
  below_min: "critical",
  changed: "warning",
};

/** Status is never colour alone: every badge carries an icon and a label. */
export function Badge({ status, children }: { status: string; children?: ReactNode }) {
  return (
    <span className={`badge tone-${STATUS_TONE[status] ?? "neutral"}`}>
      <span aria-hidden="true">{STATUS_ICON[status] ?? "•"}</span> {children ?? status.replace("_", " ")}
    </span>
  );
}

export function ScoreBar({ value, label }: { value: number | null | undefined; label?: string }) {
  const v = value ?? 0;
  return (
    <span className="scorebar" title={label}>
      <span className="scorebar-track" aria-hidden="true">
        <span className="scorebar-fill" style={{ width: `${Math.max(0, Math.min(1, v)) * 100}%` }} />
      </span>
      <span className="num">{pct(value)}</span>
    </span>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>;
}
