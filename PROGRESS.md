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

## Test status

- pytest: **131 passed, 1 skipped** (the skip is the Postgres round trip without
  `LLM_EVAL_TEST_POSTGRES_URL`; with it: 132 passed). ruff + `mypy --strict` clean.
- web: **21 vitest** tests pass, eslint + tsc clean, **3 Playwright e2e** pass.
- Docker image is built only in CI (the sandbox proxy blocks in-Dockerfile downloads).

## Next steps

- Repeats per case (`repeats: N`) with variance-aware gating for non-deterministic models.
- Response cache keyed by (model, prompt, params) so unchanged cells are not re-billed.
- Alembic migrations instead of `create_all`; SQL-side filtering/pagination for results.
- PR comment from the Action (sticky comment with the Markdown report).
- Cost tracking per run (token prices per model) and a cost column in the dashboard.
- Dashboard: dark-mode screenshot, keyboard navigation for the trend chart, run labels editing.
- Batch API mode for large suites (50% cheaper, async).
