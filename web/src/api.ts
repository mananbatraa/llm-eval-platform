import type {
  Calibration,
  Comparison,
  ResultPage,
  ReviewQueue,
  Run,
  SuiteFile,
  SuiteInfo,
  TrendPoint,
} from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

const BASE = import.meta.env.VITE_API_BASE ?? "";

function qs(params: Record<string, string | number | undefined | null>): string {
  const entries = Object.entries(params).filter(
    (e): e is [string, string | number] => e[1] !== undefined && e[1] !== null && e[1] !== "",
  );
  if (!entries.length) return "";
  return "?" + new URLSearchParams(entries.map(([k, v]) => [k, String(v)])).toString();
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(BASE + path, {
    ...init,
    headers: { Accept: "application/json", ...(init?.body ? { "Content-Type": "application/json" } : {}) },
  });
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail)) message = body.detail.map((d) => d?.msg ?? String(d)).join("; ");
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, message);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  suites: (signal?: AbortSignal) => request<SuiteInfo[]>("/api/suites", { signal }),
  suiteFiles: (signal?: AbortSignal) => request<SuiteFile[]>("/api/suite-files", { signal }),
  trend: (suite: string, signal?: AbortSignal) =>
    request<TrendPoint[]>(`/api/suites/${encodeURIComponent(suite)}/trend`, { signal }),
  runs: (params: { suite?: string; limit?: number; offset?: number }, signal?: AbortSignal) =>
    request<Run[]>(`/api/runs${qs(params)}`, { signal }),
  run: (id: string, signal?: AbortSignal) => request<Run>(`/api/runs/${encodeURIComponent(id)}`, { signal }),
  results: (
    id: string,
    params: { cell?: string; outcome?: string; q?: string; limit?: number; offset?: number },
    signal?: AbortSignal,
  ) => request<ResultPage>(`/api/runs/${encodeURIComponent(id)}/results${qs(params)}`, { signal }),
  compare: (base: string, head: string, maxDrop?: number, signal?: AbortSignal) =>
    request<Comparison>(`/api/compare${qs({ base, head, max_drop: maxDrop })}`, { signal }),
  startRun: (body: { suite_file: string; models?: string[]; label?: string; cache?: "off" | "use" | "refresh"; repeats?: number }) =>
    request<{ run_id: string; status: string }>("/api/runs", { method: "POST", body: JSON.stringify(body) }),
  // an empty blind_for is the unnamed reviewer, so it must be sent (qs would drop it)
  calibration: (id: string, reviewer: string, signal?: AbortSignal) =>
    request<Calibration[]>(
      `/api/runs/${encodeURIComponent(id)}/calibration?blind_for=${encodeURIComponent(reviewer)}`,
      { signal },
    ),
  review: (id: string, scorer: string, reviewer: string, signal?: AbortSignal) =>
    request<ReviewQueue>(`/api/runs/${encodeURIComponent(id)}/review${qs({ scorer, reviewer, limit: 200 })}`, {
      signal,
    }),
  saveLabel: (id: string, body: { scorer: string; key: string; reviewer: string; passed: boolean; note?: string }) =>
    request<unknown>(`/api/runs/${encodeURIComponent(id)}/labels`, { method: "PUT", body: JSON.stringify(body) }),
  deleteLabel: (id: string, scorer: string, key: string, reviewer: string) =>
    request<void>(`/api/runs/${encodeURIComponent(id)}/labels${qs({ scorer, key, reviewer })}`, { method: "DELETE" }),
  deleteRun: (id: string) => request<void>(`/api/runs/${encodeURIComponent(id)}`, { method: "DELETE" }),
};
