// Mirrors the API's pydantic models (src/llm_eval/api/schemas.py, results.py, regression.py).

export interface Score {
  value: number;
  passed: boolean;
  reason: string;
  details: Record<string, unknown>;
}

export interface ScorerStats {
  mean: number;
  pass_rate: number;
  n: number;
  stdev: number;
}

export interface CellSummary {
  prompt_id: string;
  model_id: string;
  n_cases: number;
  n_errors: number;
  pass_rate: number;
  overall: number;
  scorers: Record<string, ScorerStats>;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  input_tokens: number;
  output_tokens: number;
  /** Optional so payloads from older servers still type-check. */
  n_cached?: number;
  cost_usd?: number | null;
  judge_cost_usd?: number | null;
  saved_usd?: number | null;
  /** Samples per case (1 unless the suite sets `repeats`). */
  repeats?: number;
  n_samples?: number;
  /** pass^k: share of cases that passed on every repeat; null without repeats. */
  pass_all_rate?: number | null;
  flaky_cases?: string[];
}

export interface RunSummary {
  cells: Record<string, CellSummary>;
  overall: number;
  pass_rate: number;
  n_results: number;
  n_errors: number;
  n_cached?: number;
  cost_usd?: number | null;
  saved_usd?: number | null;
  repeats?: number;
  n_flaky?: number;
}

export interface Run {
  id: string;
  suite_name: string;
  suite_hash: string;
  status: "running" | "completed" | "failed" | string;
  label: string | null;
  git_sha: string | null;
  git_branch: string | null;
  created_at: string;
  finished_at: string | null;
  duration_s: number | null;
  error: string | null;
  weights: Record<string, number>;
  summary: RunSummary;
}

export interface CaseResult {
  case_id: string;
  prompt_id: string;
  model_id: string;
  repeat?: number;
  vars: Record<string, unknown>;
  expected: unknown;
  rendered_prompt: string;
  output: string | null;
  error: string | null;
  latency_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd?: number | null;
  judge_cost_usd?: number | null;
  cached?: boolean;
  scores: Record<string, Score>;
  passed_all: boolean;
  overall_score: number;
}

export interface ResultPage {
  total: number;
  items: CaseResult[];
}

export interface SuiteInfo {
  name: string;
  run_count: number;
  last_run_at: string | null;
  latest_run_id: string | null;
  latest_overall: number | null;
  latest_pass_rate: number | null;
}

export interface SuiteFile {
  file: string;
  name: string | null;
  valid: boolean;
  error: string | null;
  models: string[];
  prompts: string[];
  n_cases: number;
  repeats?: number;
}

export interface TrendPoint {
  run_id: string;
  created_at: string;
  git_sha: string | null;
  git_branch: string | null;
  label: string | null;
  overall: number;
  pass_rate: number;
  cells: Record<string, CellSummary>;
}

export type ScorerStatus = "regressed" | "improved" | "unchanged" | "below_min" | "new" | "missing";
export type CaseChange = "regressed" | "fixed" | "changed" | "same" | "new" | "missing";

export interface ScorerDiff {
  cell: string;
  base_cell: string | null;
  scorer: string;
  base_mean: number | null;
  head_mean: number | null;
  delta: number | null;
  n_paired: number;
  ci_low: number | null;
  ci_high: number | null;
  significant: boolean;
  min_score: number | null;
  status: ScorerStatus;
}

export interface CaseDiff {
  cell: string;
  case_id: string;
  change: CaseChange;
  base_overall: number | null;
  head_overall: number | null;
  base_passed: boolean | null;
  head_passed: boolean | null;
  base_output: string | null;
  head_output: string | null;
  base_error: string | null;
  head_error: string | null;
  base_pass_rate?: number | null;
  head_pass_rate?: number | null;
  head_flaky?: boolean;
  scorer_deltas: Record<string, number>;
}

export interface Comparison {
  base_id: string | null;
  head_id: string;
  suite_name: string;
  same_config: boolean;
  passed: boolean;
  reasons: string[];
  cell_pairs: Record<string, string>;
  scorers: ScorerDiff[];
  cases: CaseDiff[];
  counts: Record<string, number>;
  base_cost_usd?: number | null;
  head_cost_usd?: number | null;
  over_budget?: boolean;
  too_flaky?: string[];
}

export interface CutoffStats {
  cutoff: number;
  /** The same pass mark on an LLM judge's 1-5 scale. */
  raw_score: number | null;
  current: boolean;
  agreement: number;
  kappa: number | null;
  false_pass: number;
  false_fail: number;
}

export interface Disagreement {
  key: string;
  case_id: string;
  cell: string;
  repeat: number;
  human_passed: boolean;
  scorer_passed: boolean;
  value: number;
  reason: string;
  note: string;
  output: string | null;
}

/** People gave different verdicts on this answer. */
export interface SplitAnswer {
  key: string;
  case_id: string;
  output: string | null;
  votes: { reviewer: string; passed: boolean; note: string }[];
}

/** Agreement between people on the answers that two or more of them labelled. */
export interface HumanAgreement {
  n_answers: number;
  n_split: number;
  agreement: number;
  alpha: number | null;
  alpha_ci: [number, number] | null;
  strength: string | null;
  scorer_at_ceiling: boolean | null;
}

export interface Calibration {
  run_id: string;
  suite_name: string;
  scorer: string;
  is_judge: boolean;
  n_answers: number;
  n_labels: number;
  n_judgements: number;
  n_scorer_errors: number;
  confusion: { true_pass: number; false_pass: number; false_fail: number; true_fail: number };
  agreement: number | null;
  kappa: number | null;
  kappa_ci: [number, number] | null;
  strength: string | null;
  false_pass_rate: number | null;
  false_fail_rate: number | null;
  cutoffs: CutoffStats[];
  suggested_cutoff: CutoffStats | null;
  disagreements: Disagreement[];
  reviewers: { reviewer: string; n_labels: number }[];
  human: HumanAgreement | null;
  split_answers: SplitAnswer[];
  /** Rows left out because this reviewer has not labelled those answers yet. */
  n_hidden: number;
}

/** An answer to label; the API leaves the scorer's verdict out on purpose. */
export interface ReviewItem {
  key: string;
  case_id: string;
  rendered_prompt: string;
  expected: unknown;
  output: string | null;
  n_results: number;
}

export interface ReviewQueue {
  scorer: string;
  total: number;
  labelled: number;
  items: ReviewItem[];
}
