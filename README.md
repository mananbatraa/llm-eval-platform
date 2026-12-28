# llm-eval-platform

[![CI](https://github.com/mananbatraa/llm-eval-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/mananbatraa/llm-eval-platform/actions/workflows/ci.yml)

Regression testing for prompts and models. You describe an eval suite in YAML (a dataset, the
prompts and models to try, and how to score the outputs). `llm-eval` runs every
`prompt x model x case` combination, stores the scores, compares each run with a baseline and
**fails CI when a score drops past a threshold**. A React dashboard shows trends over time and
puts the outputs of two runs side by side.

![Compare two runs](docs/compare.png)

## Features

- **YAML suites**: inline cases or `jsonl` / `json` / `yaml` / `csv` datasets, `{{var}}` templates
  (dotted paths too), several prompts and models per suite. Missing template variables and bad
  regexes are caught at load time, before any model is called.
- **Scorers**: `exact_match`, `contains`, `regex`, `json_schema` (optionally also equal to the
  expected JSON), `embedding_similarity`, `llm_judge` (Claude grades against a rubric) and
  `python` (your own function). Each score is normalised to 0..1 with a pass/fail verdict and a
  reason, and scorers can be weighted.
- **Providers**: Claude through the official Anthropic SDK, plus a deterministic `mock` provider
  so suites run offline, in tests and in CI without an API key.
- **Storage**: runs and per-case results in SQLite (default) or Postgres, via SQLAlchemy.
- **Cost tracking**: every result records the estimated price of its model call and of the
  LLM-judge calls that graded it, from the token counts the API reports and a built-in Claude
  price table (overridable per model). Runs, cells, the CLI, Markdown reports and the dashboard
  show spend, and `max_cost_usd` turns a budget into a gate.
- **Response cache**: `--cache use` replays the output of an identical earlier model call
  (same model, settings, system prompt and prompt) instead of paying for it again, so re-running
  a suite after changing only a scorer or a threshold is free.
- **Repeated sampling**: `repeats: N` answers every case N times. Runs report **pass^k** (cases
  that passed on every sample) and the **flaky** cases, the regression CI becomes a hierarchical
  bootstrap that includes the model's own run-to-run noise, and `max_flaky_rate` can gate on
  consistency.
- **Regression detection**: per-scorer mean deltas with a **paired bootstrap 95% CI**, per-case
  pass→fail flips, optional significance requirement, and absolute score floors.
- **Judge calibration**: label answers by hand without seeing the scorer's verdict, then get
  Cohen's kappa with a 95% CI, the errors in each direction and the pass mark that fits people
  best. `llm-eval calibrate --min-kappa` fails CI when a scorer cannot be trusted. Several people
  can label the same answers, blind to each other, which shows how much agreement is possible.
- **CLI + GitHub Action**: `llm-eval run --fail-on-regression` exits 1 on a regression and writes a
  Markdown report to the job summary. The baseline can be the last stored run or a committed JSON
  export.
- **Dashboard**: suites overview, trend chart per prompt/model, run detail with filterable
  results, run comparison with score diffs and side-by-side outputs. You can also start runs from
  the dashboard.

## Architecture

```mermaid
flowchart LR
    subgraph Define
      Y[suite.yaml<br/>dataset · prompts · models · scorers · thresholds]
    end
    subgraph Engine["llm_eval (Python)"]
      L[suite loader<br/>pydantic validation] --> R[async runner<br/>cases × repeats · semaphore · timeouts]
      R --> K[(response cache)]
      R --> P{providers}
      P -->|anthropic SDK| C[(Claude API)]
      P --> M[mock]
      R --> S[scorers]
      S -->|llm_judge| C
      R --> DB[(SQLite / Postgres)]
      H[human labels] --> CAL[calibration<br/>kappa · pass marks]
      DB --> CAL
      DB --> G[regression gate<br/>hierarchical bootstrap · floors · flakiness]
    end
    Y --> L
    CLI[llm-eval CLI] --> R
    CLI --> G
    GA[GitHub Action] --> CLI
    API[FastAPI REST] --> DB
    API --> G
    API -->|background runs| R
    UI[React dashboard] --> API
    UI -->|blind review| H
```

| Path | What it does |
|---|---|
| `src/llm_eval/suite.py` | YAML schema (pydantic), dataset loading, templating, config hash |
| `src/llm_eval/providers/` | `Provider` protocol, Claude provider, mock provider |
| `src/llm_eval/scorers/` | The scorers and their registry |
| `src/llm_eval/runner.py` | Runs the cross product concurrently, isolates failures, prices each call |
| `src/llm_eval/pricing.py` | Built-in Claude price table and cost arithmetic |
| `src/llm_eval/storage/cache.py` | Response cache (cache keys, SQL-backed store, stats) |
| `src/llm_eval/results.py` | Result models and aggregation (per cell, per scorer, latency percentiles, pass^k, flaky cases) |
| `src/llm_eval/regression.py` | Run comparison, paired and hierarchical bootstrap CIs, gate decision |
| `src/llm_eval/calibration.py` | Human labels, Cohen's kappa and Krippendorff's alpha with clustered bootstrap CIs, pass-mark sweep |
| `src/llm_eval/storage/` | SQLAlchemy models and repository |
| `src/llm_eval/cli.py`, `api/` | Typer CLI and FastAPI app (also serves the built dashboard) |
| `web/` | Vite + React + TypeScript dashboard |
| `action.yml` | Composite GitHub Action wrapping `llm-eval run` |

## Quick start

```bash
uv sync
uv run llm-eval validate examples/suites/ticket-triage.yaml

# Offline: both models are mocks; `candidate` gets three tickets wrong.
uv run llm-eval run examples/suites/ticket-triage.yaml -m baseline
uv run llm-eval run examples/suites/ticket-triage.yaml -m candidate --fail-on-regression
echo $?   # 1: the label score fell from 100% to 75%

uv run llm-eval runs
uv run llm-eval serve          # API on :8000, docs at /docs
cd web && npm ci && npm run dev  # dashboard on :5173, proxies /api
```

To run against Claude, authenticate first (`ant auth login`, or set `ANTHROPIC_API_KEY`), then:

```bash
uv run llm-eval run examples/suites/claude-qa.yaml
```

### Docker

```bash
docker compose up -d --build     # Postgres + API + dashboard on http://localhost:8000
docker compose run --rm seed     # store a few offline example runs
```

## Writing a suite

```yaml
name: ticket-triage
dataset:
  path: ../data/tickets.jsonl          # {"id": "t01", "vars": {"ticket": "..."}, "expected": "billing"}
prompts:
  - id: v1
    system: You are a support triage assistant. Answer with a single label.
    template: |
      Classify this ticket as one of: billing, bug, feature_request, account.
      Ticket: {{ticket}}
models:
  - id: opus
    provider: anthropic
    model: claude-opus-5-5
    max_tokens: 1024
    effort: low                        # low | medium | high | xhigh | max
    # pricing: {input_per_mtok: 4, output_per_mtok: 20}  # only to override the built-in table
  - id: offline
    provider: mock                     # expected | echo | static, plus per-case `responses`
scorers:
  - type: exact_match
    name: label
  - type: regex
    pattern: "^(billing|bug|feature_request|account)$"
    full_match: true
  - type: llm_judge
    rubric: The label fits the ticket; ambiguous tickets may take either plausible label.
    weight: 2
thresholds:
  max_drop: 0.05                       # fail when any scorer mean drops more than 5 points
  min_score: {label: 0.8}              # absolute floor, checked even without a baseline
  require_significant: false           # true: also require the bootstrap CI to exclude 0
  max_cost_usd: 2.50                   # fail when the run's estimated spend exceeds this
  max_flaky_rate: 0.1                  # with repeats: fail when >10% of a cell's cases are flaky
repeats: 1                             # samples per case (1-50); see "Repeated sampling"
```

`llm-eval schema` prints the full JSON Schema of the suite format, for editor validation.

| Scorer | Options |
|---|---|
| `exact_match` | `case_sensitive`, `strip` (collapses whitespace) |
| `contains` | `values`, `mode: all\|any`, `use_expected`, `case_sensitive` (partial credit in `all` mode) |
| `regex` | `pattern`, `ignore_case`, `full_match`, `negate` |
| `json_schema` | `schema`, `match_expected`. Accepts outputs wrapped in a ```` ```json ```` fence |
| `embedding_similarity` | `threshold`, `embedder: hashing\|sentence-transformers`, `embedder_model` |
| `llm_judge` | `rubric`, `model` (default `LLM_EVAL_JUDGE_MODEL`), `pass_score` (1-5), `effort`, `include_expected` |
| `python` | `function: package.module:func`, `params`. The function gets a `ScoreContext` and returns a `Score`, float, bool or dict |

## Repeated sampling

One answer per case cannot tell a model that is wrong from a model that is *sometimes* wrong.
Set `repeats: N` in the suite (or pass `--repeats N`, or "Samples per case" in the dashboard)
and every `prompt x model x case` cell is answered N times:

```console
$ llm-eval run examples/suites/flaky-triage.yaml --baseline none
┏━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━┳━━━━━━━━┓
┃ prompt/model ┃  label ┃   pass ┃ pass^5 ┃ flaky ┃ errors ┃ ...
┡━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━╇━━━━━━━━┩
│ v1/jittery   │  95.0% │  95.0% │  75.0% │     3 │      0 │
│ v1/steady    │ 100.0% │ 100.0% │ 100.0% │     0 │      0 │
└──────────────┴────────┴────────┴────────┴───────┴────────┘
overall 97.5%, pass rate 97.5%, 0.0s, 5 repeats per case, 3 flaky, est. cost $0.0115
```

- **pass^k** is the share of cases that passed on *all* k samples: the number to watch when a
  user gets one shot. A 95% per-sample pass rate can hide a 75% pass^5.
- **Flaky cases** passed on some samples and failed on others. The dashboard lists them on hover,
  filters results to them (`outcome=flaky` in the API) and tags each result with its sample
  number; the compare page marks them and shows the share of samples that passed on each side.
- **Noise-aware gate.** With repeats, the regression CI is a *hierarchical* bootstrap: each
  resample draws cases with replacement, then draws samples with replacement inside each drawn
  case, on both runs independently. The interval therefore widens with the model's own
  inconsistency, and `require_significant: true` stops flagging drops that resampling the same
  model could produce. Case-level pass/fail flips use the majority of samples.
- **Consistency gate.** `thresholds.max_flaky_rate` fails the run when more than that share of a
  cell's cases are flaky, even when the mean score looks fine.
- **Cache.** Each sample has its own cache key (sample 0 keeps the single-sample key), so a cached
  re-run replays the same N distinct samples instead of one answer N times.

`repeats: 1` (the default) is left out of the config hash, so suites written before this feature
keep their hash and their baselines. The `mock` provider's `noise_rate` (seeded, reproducible)
simulates an inconsistent model for demos and tests.

## Can you trust the judge?

Every gate above rests on the scorers being right, and an LLM judge is itself a model that can be
wrong. Calibration measures that against people:

![Label answers and compare the scorer with people](docs/calibration.png)

1. Open a run and choose **Check scorers against people**. Answers come one at a time; mark each
   one with <kbd>P</kbd> or <kbd>F</kbd> (<kbd>S</kbd> skips, <kbd>U</kbd> undoes).
2. Read the agreement. **Cohen's kappa** is agreement beyond chance: a judge that passes
   everything agrees with people 90% of the time on a suite where 90% of answers are good, and
   scores a kappa of 0.
3. Change the rubric, the judge model or `pass_score` and run again with `--cache use`. The outputs
   are replayed, so the labels you already have grade the new judge.

The same numbers are available without a browser, from the database or from two committed files:

```console
$ llm-eval run examples/suites/support-answers.yaml --baseline none -o run.json
$ llm-eval calibrate run.json --labels examples/labels/support-answers.jsonl --min-kappa 0.6
key_fact (scorer): 24 of 24 answers labelled
kappa 0.73 (95% CI 0.40 to 1.00), substantial, agreement 87.5%
...
similarity (scorer): 24 of 24 answers labelled
kappa 0.50 (95% CI 0.15 to 0.83), moderate, agreement 75.0%
...
✗ similarity: kappa 0.50 is below 0.60
$ echo $?
1
```

This example runs offline on canned answers with sample labels, so it shows the workflow and says
nothing about a real model. The wide intervals are the point: 24 labels are enough to
catch a bad scorer, not enough to certify a good one. `--min-labels` (default 20) keeps the gate
from passing on a handful.

### How much agreement is possible?

A kappa of 0.7 is poor if people agree at 0.95 and as good as it gets if they agree at 0.7. Have a
second person enter their name on the review page: they get the full queue in the same random
order, and the verdicts of the scorer and of other people stay hidden for every answer they have
not labelled yet. Or keep one label file per reviewer:

```console
$ llm-eval calibrate run.json -s key_fact --labels examples/labels/support-answers.jsonl \
    --labels examples/labels/support-answers-second-reader.jsonl
key_fact (scorer): 24 of 24 answers labelled
kappa 0.82 (95% CI 0.58 to 1.00), almost perfect, agreement 91.7%
...
between people: alpha 0.83 (95% CI 0.53 to 1.00), almost perfect, agreement 91.7% on 24 answers with several labels
labels by reviewer: unnamed 24, second-reader 24
  cancel (v1/assistant): key_fact passed it, human says fail
  password: people are split (unnamed pass, second-reader fail)
  warranty: people are split (unnamed pass, second-reader fail)
```

When a scorer agrees with people at least as well as they agree with each other, the report says
so: the split answers point at an unclear rubric, and more tuning would only fit one person's taste.

Names are not accounts. The API has no login, so a name separates reviewers who cooperate and
proves nothing about who they are. Labels saved without a name, including all labels from before
reviewers existed, belong to one unnamed reviewer.

Move labels between databases, or into git, with
`llm-eval labels export <suite> -o labels.jsonl` and `llm-eval labels import labels.jsonl`.

## Costs and the response cache

Each result stores `cost_usd` (its model call) and `judge_cost_usd` (the `llm_judge` calls that
scored it). Prices come from a built-in table of current Claude models at first-party API rates
(`src/llm_eval/pricing.py`); a dated snapshot id resolves to its base model, and when a server-side
fallback answers, the model that actually answered is priced. Add `pricing:` to a model to
override the table, for example for partner-platform rates or for a mock model in a demo. A model
with no known price shows its cost as unknown (`-`), never as $0, and `llm-eval run` warns about
it. Costs are estimates from reported token counts.

```bash
llm-eval run suite.yaml --cache use       # replay identical calls, store new ones
llm-eval run suite.yaml --cache refresh   # call the model again and overwrite the cache
llm-eval cache stats                      # entries and replays
llm-eval cache clear --older-than-days 30
```

The cache key is a SHA-256 of the provider identity (model, `max_tokens`, `effort`,
`fallbacks`), the system prompt and the rendered prompt, so any change that could alter an output
misses. The suite's own model `id` is a label and is not part of the key. Cached results are
marked `cached` and cost nothing in the run's spend; the run reports what they saved instead.
Judges are always called fresh, because grading is what you usually iterate on. The cache is off
by default: an eval of a non-deterministic model should usually sample it again, so replaying is
something you opt into (`--cache`, `LLM_EVAL_CACHE_MODE`, or the dashboard's "Reuse cached
outputs" box). The `mock` provider is never cached. If the cache's database fails, the runner logs
a warning and calls the model, so a cache problem never fails a run.

## CI regression gate

```yaml
- uses: mananbatraa/llm-eval-platform@main
  with:
    suite: evals/support.yaml
    baseline: evals/baselines/support.json   # or "auto" with a shared database-url
    max-drop: "0.03"
  env:
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

Outputs: `passed`, `run-file` (JSON export of the run) and `report` (Markdown, also appended to
the job summary). Refresh a committed baseline with
`llm-eval run suite.yaml --no-store --baseline none -o evals/baselines/support.json`.
This repository's own CI uses the action twice: once to show that the baseline model passes, and
once to show that the regressed `candidate` model fails the gate (`eval-gate` job).

## Dashboard

| Trend per prompt/model | Run detail |
|---|---|
| ![Trend](docs/suite-trend.png) | ![Run](docs/run.png) |

The trend chart is hand-written SVG (no chart library). It has a crosshair tooltip and a
legend, can switch to a table view, and colours each prompt/model series from a fixed,
colour-blind-checked categorical palette. A run that is still executing refreshes itself until it
finishes.

## Design decisions

- **Paired bootstrap, not a bare mean diff.** Eval sets are small, so a 5-point drop on 20 cases
  is often noise. Both runs score the same cases, so the gate resamples the per-case differences
  (2,000 resamples, seeded so results are reproducible) and reports a 95% CI. `max_drop` stays the
  primary rule, since a CI alone would let large but noisy drops through. `require_significant`
  adds the CI as a second condition for teams that prefer fewer false alarms.
- **Repeats are resampled hierarchically.** Averaging the N samples of a case and bootstrapping
  those averages would treat each average as exact. Resampling the samples inside each case too
  propagates the within-case variance into the CI, which is what a second run of the same model
  would show. The per-case averages remain the paired differences, so a baseline with a
  different number of repeats still compares case for case.
- **Labels belong to answers, not runs.** A label is keyed by a hash of what a grader sees (case,
  prompt, expected value, output). It survives deleting the run, covers repeated samples that gave
  the same answer, and carries over to a later run with a different judge.
- **Labelling is blind and in random order.** The review API leaves the scorer's verdict out, since
  seeing it pulls reviewers towards agreeing. The queue is in hash order, so whatever part of it
  gets labelled is a random sample of the run.
- **The kappa interval resamples answers.** Several gradings and several labels of one answer are
  drawn together by the bootstrap. Grading the same 20 answers ten times, or having a second person
  confirm them, does not shrink the interval.
- **Every reviewer's label counts, with no majority vote.** A vote has no answer for a 1-1 split, and
  dropping split answers would remove the hard ones and flatter the scorer. The scorer is compared
  with each label instead, which is also what "people against people" measures.
- **Alpha between people, kappa for the scorer.** Reviewers rarely label the same set, and there may
  be more than two. Krippendorff's alpha handles both and is chance-corrected like kappa. The two
  are close but not identical when reviewers differ in strictness, so read a small gap as a tie.
- **The suggested pass mark is a hint.** It is picked on the same labels it is scored on, so its
  kappa is optimistic. Confirm it on newly labelled answers before relying on it.
- **Floors are separate from deltas.** `min_score` gates on the head run alone, so a project's
  very first run, or a run with no comparable baseline, is still checked.
- **Errors count as failures.** A timed-out, refused or failed model call scores 0 on every
  scorer and is reported with its error. A provider outage therefore looks like a regression
  rather than quietly shrinking the denominator.
- **A failing scorer never sinks the run.** Each scorer runs with its own timeout and exception
  boundary. Its failure becomes a 0 score that carries the reason.
- **Claude calls.** Requests go through the official SDK's async client: one shared client with
  connection pooling and the SDK's built-in retries. Requests send no sampling parameters,
  because current Claude models reject them; `effort` is the cost/depth knob. The judge uses
  structured outputs (a JSON-schema verdict with `score` constrained to 1-5), so verdicts always
  parse. It wraps the graded text in tags it is told to treat as data, which makes prompt
  injection from model outputs harder. The judge opts into the API's server-side refusal
  fallback. Models under test do not, unless a suite sets `fallbacks: default`, because a silent
  fallback would change which model is being evaluated.
- **Offline-first.** The `mock` provider and the dependency-free `hashing` embedder let every
  example suite, the test suite and CI run without network access or keys. Tests mock Claude at the
  HTTP layer (`httpx2.MockTransport` behind a real `AsyncAnthropic` client), so they also check the
  exact request bodies sent.
- **Comparable runs.** Each run stores a hash of its resolved suite config. The comparison warns
  when the two hashes differ, because then a delta may come from a changed suite rather than a
  changed model.
- **Unknown cost is not zero.** Spend is summed only over results with a known price, and a run
  with none reports no cost at all. A budget gate therefore never passes because a price is
  missing from the table by accident; the CLI warns about unpriced models instead.
- **Prices stay out of the config hash.** Changing a price or a budget does not change what the
  models produce, so it does not make otherwise identical runs incomparable.
- **Schema upgrades in place.** `create_schema` adds missing nullable columns with `ALTER TABLE`,
  so a database from an earlier version keeps working without a migration tool. The one change to
  a primary key (the reviewer of a label) copies the table in a single locked transaction.
- **Baselines without infrastructure.** CI runners are ephemeral, so the gate can compare against
  a committed JSON export as well as against the latest run in a shared database.

## Configuration

All settings are environment variables (or `.env`, see `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_EVAL_DATABASE_URL` | `sqlite:///./llm_eval.db` | SQLAlchemy URL (`postgresql+psycopg://...` for Postgres) |
| `LLM_EVAL_JUDGE_MODEL` | `claude-opus-5-5` | Default model for `llm_judge` scorers |
| `LLM_EVAL_CACHE_MODE` | `off` | Response cache: `off`, `use` or `refresh` |
| `LLM_EVAL_MAX_CONCURRENCY` | `8` | Parallel model calls per run |
| `LLM_EVAL_REQUEST_TIMEOUT_S` | `120` | Per-call timeout (model and scorer) |
| `LLM_EVAL_SUITES_DIR` | `examples/suites` | Suite files the API may start runs from |
| `LLM_EVAL_WEB_DIST` | unset | Built dashboard to serve at `/` |
| `ANTHROPIC_API_KEY` | unset | Needed only for `anthropic` models and `llm_judge` (or use `ant auth login`) |

## Development

```bash
uv sync
uv run pytest                     # Postgres tests run when LLM_EVAL_TEST_POSTGRES_URL is set
uv run ruff check src tests && uv run ruff format --check src tests && uv run mypy

cd web
npm ci
npm run lint && npm run typecheck && npm test
npm run build && npx playwright test   # e2e against the real API, seeded with offline runs
```

CI (`.github/workflows/ci.yml`) runs the Python checks against Postgres, the dashboard checks with
Playwright, the eval-gate and calibration demos and a Docker Compose smoke test.

## License

MIT
