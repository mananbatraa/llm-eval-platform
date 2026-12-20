#!/usr/bin/env bash
# Seed a throwaway database with two offline runs, then serve the API + built dashboard.
set -euo pipefail
cd "$(dirname "$0")/../.."
DB_DIR="$(mktemp -d)"
export LLM_EVAL_DATABASE_URL="sqlite:///${DB_DIR}/e2e.db"
export LLM_EVAL_SUITES_DIR="examples/suites"
export LLM_EVAL_WEB_DIST="web/dist"
uv run --frozen llm-eval run examples/suites/ticket-triage.yaml -m baseline --label base --baseline none > /dev/null
uv run --frozen llm-eval run examples/suites/ticket-triage.yaml -m candidate --label cand --baseline none > /dev/null
exec uv run --frozen llm-eval serve --port "${E2E_PORT:-8765}"
