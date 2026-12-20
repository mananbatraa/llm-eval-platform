from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

from llm_eval.results import CaseResult, RunReport, Score, summarize
from llm_eval.storage import Repository

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples" / "suites"


def message_json(
    text: str = "ok",
    *,
    model: str = "claude-opus-5-5",
    stop_reason: str = "end_turn",
    stop_details: dict[str, Any] | None = None,
    usage: tuple[int, int] = (12, 4),
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}] if text else [],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": usage[0], "output_tokens": usage[1]},
    }
    if stop_details is not None:
        body["stop_details"] = stop_details
    return body


class FakeAnthropic:
    """Records requests sent through a real SDK client backed by an httpx2 MockTransport."""

    def __init__(self, handler: Callable[[dict[str, Any], httpx2.Request], httpx2.Response]):
        self.requests: list[dict[str, Any]] = []
        self.headers: list[httpx2.Headers] = []

        def _handle(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            self.requests.append(body)
            self.headers.append(request.headers)
            return handler(body, request)

        self._transport = httpx2.MockTransport(_handle)

    def client(self) -> anthropic.AsyncAnthropic:
        return anthropic.AsyncAnthropic(
            api_key="test-key",
            http_client=httpx2.AsyncClient(transport=self._transport),
            max_retries=0,
        )


@pytest.fixture
def fake_anthropic() -> Callable[..., FakeAnthropic]:
    return FakeAnthropic


@pytest.fixture
def repo(tmp_path: Path) -> Repository:
    r = Repository(f"sqlite:///{tmp_path / 'test.db'}")
    r.create_schema()
    return r


def make_result(
    case_id: str,
    scores: dict[str, float],
    *,
    prompt: str = "p",
    model: str = "m",
    output: str = "out",
    error: str | None = None,
    repeat: int = 0,
) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        prompt_id=prompt,
        model_id=model,
        repeat=repeat,
        output=None if error else output,
        error=error,
        latency_ms=10.0,
        scores={k: Score(value=v, passed=v >= 0.5) for k, v in scores.items()},
    )


def make_report(
    run_id: str,
    results: list[CaseResult],
    *,
    suite: str = "s",
    suite_hash: str = "h",
    branch: str | None = None,
    created_at: Any = None,
) -> RunReport:
    from datetime import UTC, datetime

    return RunReport(
        id=run_id,
        suite_name=suite,
        suite_hash=suite_hash,
        git_branch=branch,
        created_at=created_at or datetime.now(UTC),
        summary=summarize(results),
        results=results,
    )
