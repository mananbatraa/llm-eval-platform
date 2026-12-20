import { vi } from "vitest";
import type { CellSummary, Comparison, ResultPage, Run, TrendPoint } from "../types";

export function cell(prompt: string, model: string, overall: number, scorers: Record<string, number>): CellSummary {
  return {
    prompt_id: prompt,
    model_id: model,
    n_cases: 4,
    n_errors: 0,
    pass_rate: overall,
    overall,
    scorers: Object.fromEntries(Object.entries(scorers).map(([k, v]) => [k, { mean: v, pass_rate: v, n: 4, stdev: 0 }])),
    latency_p50_ms: 120,
    latency_p95_ms: 1500,
    input_tokens: 1000,
    output_tokens: 200,
  };
}

export function run(id: string, overrides: Partial<Run> = {}): Run {
  const c = cell("v1", "opus", 0.75, { label: 0.75, judge: 0.5 });
  return {
    id,
    suite_name: "triage",
    suite_hash: "abc123",
    status: "completed",
    label: null,
    git_sha: "0123456789abcdef",
    git_branch: "main",
    created_at: new Date(Date.now() - 3600_000).toISOString(),
    finished_at: null,
    duration_s: 2.5,
    error: null,
    weights: { label: 1, judge: 2 },
    summary: { cells: { "v1/opus": c }, overall: 0.75, pass_rate: 0.75, n_results: 4, n_errors: 0 },
    ...overrides,
  };
}

export const trendPoints: TrendPoint[] = [
  { run_id: "r1", created_at: "2026-12-01T00:00:00Z", git_sha: "aaaaaaa1", git_branch: "main", label: null, overall: 0.9, pass_rate: 0.9, cells: { "v1/a": cell("v1", "a", 0.9, { label: 0.9 }) } },
  { run_id: "r2", created_at: "2026-12-02T00:00:00Z", git_sha: "bbbbbbb2", git_branch: "main", label: "nightly", overall: 0.7, pass_rate: 0.6, cells: { "v1/a": cell("v1", "a", 0.7, { label: 0.6 }), "v1/b": cell("v1", "b", 0.5, { label: 0.5 }) } },
];

export const results: ResultPage = {
  total: 2,
  items: [
    {
      case_id: "t01", prompt_id: "v1", model_id: "opus", vars: { q: "x" }, expected: "billing",
      rendered_prompt: "Classify: charged twice", output: "billing", error: null, latency_ms: 100,
      input_tokens: 10, output_tokens: 1, passed_all: true, overall_score: 1,
      scores: { label: { value: 1, passed: true, reason: "matches expected", details: {} } },
    },
    {
      case_id: "t02", prompt_id: "v1", model_id: "opus", vars: {}, expected: "bug",
      rendered_prompt: "Classify: crash", output: null, error: "model refused (category: cyber)", latency_ms: null,
      input_tokens: null, output_tokens: null, passed_all: false, overall_score: 0,
      scores: { label: { value: 0, passed: false, reason: "not scored: model call failed", details: {} } },
    },
  ],
};

export const comparison: Comparison = {
  base_id: "r1",
  head_id: "r2",
  suite_name: "triage",
  same_config: false,
  passed: false,
  reasons: ["v1/a label: 0.900 -> 0.600 (-0.300, allowed -0.050)"],
  cell_pairs: { "v1/a": "v1/a" },
  scorers: [
    { cell: "v1/a", base_cell: "v1/a", scorer: "label", base_mean: 0.9, head_mean: 0.6, delta: -0.3, n_paired: 4, ci_low: -0.5, ci_high: -0.1, significant: true, min_score: null, status: "regressed" },
    { cell: "v1/a", base_cell: "v1/a", scorer: "judge", base_mean: 0.5, head_mean: 0.7, delta: 0.2, n_paired: 4, ci_low: 0, ci_high: 0.4, significant: false, min_score: null, status: "improved" },
  ],
  cases: [
    { cell: "v1/a", case_id: "t03", change: "regressed", base_overall: 1, head_overall: 0, base_passed: true, head_passed: false, base_output: "feature_request", head_output: "bug", base_error: null, head_error: null, scorer_deltas: { label: -1 } },
    { cell: "v1/a", case_id: "t04", change: "fixed", base_overall: 0, head_overall: 1, base_passed: false, head_passed: true, base_output: "x", head_output: "account", base_error: null, head_error: null, scorer_deltas: { label: 1 } },
    { cell: "v1/a", case_id: "t05", change: "same", base_overall: 1, head_overall: 1, base_passed: true, head_passed: true, base_output: "billing", head_output: "billing", base_error: null, head_error: null, scorer_deltas: {} },
  ],
  counts: { regressed_cases: 1, fixed_cases: 1, changed_cases: 0, regressed_scorers: 1, improved_scorers: 1, below_min: 0 },
};

type Route = [RegExp, (url: URL, init?: RequestInit) => unknown];

/** Stub global fetch with a small router; unmatched URLs return 404. */
export function mockFetch(routes: Route[]) {
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), "http://localhost");
    for (const [re, handler] of routes) {
      if (re.test(url.pathname + url.search)) {
        const body = handler(url, init);
        if (body instanceof Response) return body;
        return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
      }
    }
    return new Response(JSON.stringify({ detail: `no route for ${url.pathname}` }), { status: 404 });
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}
