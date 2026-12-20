# Progress

Handoff notes between build sessions (Dec 20 2026: three runs, 12:50 PM / 5:50 PM / 11:50 PM IST).

## Done (run 1, 12:50 PM)

- **Engine** (`src/llm_eval`): pydantic suite schema + dataset loaders (jsonl/json/yaml/csv),
  `{{var}}` templating with load-time variable checks, config hash; Claude provider (Anthropic SDK
  2.x, `effort`, opt-in server-side fallbacks, refusal handling) and mock provider; scorers
  exact_match / contains / regex / json_schema / embedding_similarity (hashing or
  sentence-transformers) / llm_judge (structured-output verdict 1-5) / python; async runner
  (semaphore, per-call timeouts, isolated scorer failures); SQLAlchemy storage (SQLite + Postgres);
  regression comparison (paired bootstrap CI, max_drop, min_score floors, require_significant,
  case flips); Markdown reports.
- **CLI**: `validate`, `run` (store, baseline auto/none/id/json, `--fail-on-regression`,
  `--output`, `--markdown`, GitHub step summary), `compare`, `runs`, `export`, `serve`, `schema`.
- **API** (FastAPI): suites, trend, suite files, runs (list/get/delete/start in background),
  results with filters, compare; serves `web/dist` as an SPA.
- **Dashboard** (`web/`, Vite 8 + React 19 + TS 6): suites + start-run form, suite trend (SVG
  chart with tooltip/legend/table view) + run picker, run detail with results, compare page.
- **GitHub Action** (`action.yml`), committed demo baseline `examples/baselines/ticket-triage.json`.
- Dockerfile (web build + uv), docker-compose (Postgres + app + `seed` tool service), CI workflow
  (python w/ Postgres, web + Playwright, eval-gate, compose smoke), README with screenshots.

## Done (run 2, 5:50 PM)

- **Cost tracking**: `pricing.py` built-in Claude price table (first-party rates as of Nov 2026,
  dated snapshot ids resolve to the base model) + per-model `pricing:` override (mock models too).
  Each result stores `cost_usd` (model call, priced as the model that actually answered) and
  `judge_cost_usd` (judge usage now recorded in the judge score's details). Cell/run summaries
  report spend, judge spend, cached count and savings; unknown prices stay unknown, never $0.
  CLI table + summary line + unpriced-model warning, Markdown reports, API, dashboard.
- **Budget gate**: `thresholds.max_cost_usd` (head-only, like floors); Comparison carries
  `base_cost_usd` / `head_cost_usd` / `over_budget`. Prices and budget stay out of the config hash.
- **Response cache**: `completion_cache` table, key = sha256(provider identity, system, prompt);
  modes off/use/refresh (`--cache`, `LLM_EVAL_CACHE_MODE`, API `cache`, dashboard checkbox);
  judges are never cached; mock models are not cacheable; cache errors degrade to live calls.
  `llm-eval cache stats|clear [--older-than-days]`.
- **In-place schema upgrade**: `create_schema` adds missing nullable columns (`ALTER TABLE`), so
  run-1 databases keep working (tested on SQLite and Postgres).
- Refreshed `docs/run.png`; README sections for costs/cache, design decisions, config table.

## Test status

- pytest: **159 passed** with `LLM_EVAL_TEST_POSTGRES_URL` set (157 passed + 2 Postgres skips
  without it). ruff + `mypy --strict` clean.
- web: **25 vitest** tests pass, eslint + tsc clean, **4 Playwright e2e** pass.
- Docker image is built only in CI (the sandbox proxy blocks in-Dockerfile downloads).

## Next steps

- Repeats per case (`repeats: N`) with variance-aware gating for non-deterministic models.
- Alembic migrations instead of `create_all`; SQL-side filtering/pagination for results.
- PR comment from the Action (sticky comment with the Markdown report).
- Cost trend on the suite page (spend per run over time) next to the score trend.
- Cache the judge too (opt-in), keyed by judge model + rubric + graded output.
- Dashboard: dark-mode screenshot, keyboard navigation for the trend chart, run labels editing.
- Batch API mode for large suites (50% cheaper, async).
