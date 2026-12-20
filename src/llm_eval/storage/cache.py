"""Response cache: replay a model's completion for an identical request instead of paying
for it again. Keys hash the provider identity (model, max_tokens, effort, ...), the system
prompt and the rendered prompt, so any change that could alter the output misses."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol

from sqlalchemy import delete, func, select, update

from llm_eval.providers.base import Completion
from llm_eval.storage.models import CompletionCacheRow
from llm_eval.storage.repository import Repository

CacheMode = Literal["off", "use", "refresh"]
"""``use`` reads hits and stores misses; ``refresh`` always calls the model and overwrites."""

KEY_VERSION = 1


def cache_key(identity: dict[str, Any], *, system: str | None, prompt: str, sample: int = 0) -> str:
    """``sample`` is the repeat index: each repeat of a case caches its own completion, so a
    cached re-run replays the same N samples instead of one sample N times. Sample 0 keeps the
    pre-``repeats`` key, so existing cache entries still hit."""
    data: dict[str, Any] = {
        "v": KEY_VERSION,
        "provider": identity,
        "system": system,
        "prompt": prompt,
    }
    if sample:
        data["sample"] = sample
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class CompletionCache(Protocol):
    def get(self, key: str) -> Completion | None: ...

    def put(self, key: str, completion: Completion) -> None: ...


@dataclass(frozen=True)
class CacheStats:
    entries: int
    hits: int
    oldest: datetime | None
    newest: datetime | None


class SqlCompletionCache:
    """Cache stored in the same database as runs (SQLite or Postgres)."""

    def __init__(self, repo: Repository) -> None:
        self.repo = repo

    def get(self, key: str) -> Completion | None:
        with self.repo.session() as s:
            row = s.get(CompletionCacheRow, key)
            if row is None:
                return None
            s.execute(
                update(CompletionCacheRow)
                .where(CompletionCacheRow.key == key)
                .values(hits=CompletionCacheRow.hits + 1)
            )
            return Completion(
                text=row.text,
                model=row.model,
                latency_ms=row.latency_ms,
                input_tokens=row.input_tokens,
                output_tokens=row.output_tokens,
                stop_reason=row.stop_reason,
            )

    def put(self, key: str, completion: Completion) -> None:
        with self.repo.session() as s:
            row = s.get(CompletionCacheRow, key)
            if row is None:
                row = CompletionCacheRow(key=key, hits=0)
                s.add(row)
            row.model = completion.model
            row.text = completion.text
            row.input_tokens = completion.input_tokens
            row.output_tokens = completion.output_tokens
            row.stop_reason = completion.stop_reason
            row.latency_ms = completion.latency_ms
            row.created_at = datetime.now(UTC)

    def stats(self) -> CacheStats:
        with self.repo.session() as s:
            entries, hits, oldest, newest = s.execute(
                select(
                    func.count(CompletionCacheRow.key),
                    func.coalesce(func.sum(CompletionCacheRow.hits), 0),
                    func.min(CompletionCacheRow.created_at),
                    func.max(CompletionCacheRow.created_at),
                )
            ).one()
        return CacheStats(
            entries=int(entries), hits=int(hits), oldest=_aware(oldest), newest=_aware(newest)
        )

    def clear(self, *, older_than: timedelta | None = None) -> int:
        stmt = delete(CompletionCacheRow)
        if older_than is not None:
            stmt = stmt.where(CompletionCacheRow.created_at < datetime.now(UTC) - older_than)
        with self.repo.session() as s:
            return int(s.execute(stmt).rowcount or 0)  # type: ignore[attr-defined]


def _aware(dt: datetime | None) -> datetime | None:
    if dt is not None and dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt
