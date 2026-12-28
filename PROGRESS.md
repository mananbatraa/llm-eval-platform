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

## Done (run 3, 11:50 PM, final)

- **Repeated sampling**: suite `repeats: N` (1-50; `--repeats`, API `repeats`, dashboard
  "Samples per case"). Each result stores its `repeat` index (nullable column, added in place).
  Cell summaries report `n_cases` (distinct), `n_samples`, `repeats`, `pass_all_rate` (pass^k)
  and `flaky_cases`; run summaries `repeats` and `n_flaky`. `repeats: 1` stays out of the config
  hash, so older suites and committed baselines keep their hash.
- **Noise-aware regression gate**: with repeats, the CI is a hierarchical bootstrap (cases, then
  samples within each case, both runs independently); case flips use the majority of samples;
  CaseDiff carries `base_pass_rate` / `head_pass_rate` / `head_flaky`. New
  `thresholds.max_flaky_rate` gate (head-only) and `too_flaky` / `counts.flaky_cases`.
- **Cache**: `cache_key(..., sample=k)`; sample 0 keeps the old key, so cached re-runs replay N
  distinct samples and old entries still hit.
- **Mock provider**: seeded `noise_rate` / `noise_text` / `noise_seed` for reproducible flakiness;
  new example `examples/suites/flaky-triage.yaml`.
- CLI table/summary and Markdown reports show pass^k and flaky counts; API `outcome=flaky` filter.
- Dashboard: pass^k + flaky columns, samples line, flaky filter, `#k` sample tags (result keys now
  include the repeat), compare page flaky tag + sample pass rates.
- README: "Repeated sampling" section, design decision, updated diagram and module table.

## Done (improvement run, Dec 23)

- **Judge calibration** (`calibration.py`): human labels keyed by answer content (`human_labels`
  table, atomic upsert), Cohen's kappa with a bootstrap CI clustered by answer, false pass / false
  fail rates, pass-mark sweep with a suggestion, disagreement list. Failed gradings are left out.
- **CLI**: `calibrate RUN [--labels f.jsonl] [--min-kappa] [--min-labels]`, `labels export|import`.
- **API**: `GET /api/runs/{id}/calibration`, `GET .../review?scorer=` (blind queue),
  `PUT` / `DELETE .../labels`.
- **Dashboard**: `/runs/:id/review` with keyboard labelling, undo, and the agreement panel.
- Offline example `examples/suites/support-answers.yaml` + sample labels; the `eval-gate` CI job
  checks that one scorer passes the kappa gate and the weaker one fails it.

## Done (improvement run, Dec 28)

- **Several reviewers per answer**: `reviewer` is part of the `human_labels` key
  (`add_reviewer_to_label_key` rebuilds older tables in one locked transaction). The scorer is
  compared with every label; people are compared with each other by Krippendorff's alpha with a
  bootstrap CI (`Calibration.human`, `split_answers`, `scorer_at_ceiling`).
- **Blind to each other**: review queue per reviewer; `GET .../calibration?blind_for=NAME` leaves
  out rows about answers that reviewer has not labelled (`n_hidden`).
- **CLI**: `calibrate --labels` can be repeated, one file per reviewer. **Dashboard**: "Your name"
  on the review page (kept in the browser), agreement between people, split answers.

## Test status

- pytest: **220 passed** with `LLM_EVAL_TEST_POSTGRES_URL` set (216 passed + 4 Postgres skips
  without it). ruff + `mypy --strict` clean.
- web: **35 vitest** tests pass, eslint + tsc clean, **6 Playwright e2e** pass.
- Docker image is built only in CI (the sandbox proxy blocks in-Dockerfile downloads).

## Next steps

- Store the judge's rubric with the run and show it on the review page.
- Adjudicate split answers on the review page; rename or merge a reviewer (`labels rename`).
- Trend chart: plot pass^k next to the mean for suites that use repeats.
- Adaptive sampling: add repeats only to cases whose samples disagree (cheaper than N for all).
- Alembic migrations instead of `create_all`; SQL-side filtering/pagination for results.
- PR comment from the Action (sticky comment with the Markdown report).
- Cost trend on the suite page (spend per run over time) next to the score trend.
- Cache the judge too (opt-in), keyed by judge model + rubric + graded output.
- Dashboard: dark-mode screenshot, keyboard navigation for the trend chart, run labels editing.
- Batch API mode for large suites (50% cheaper, async).
