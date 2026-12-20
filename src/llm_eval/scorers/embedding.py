"""Semantic similarity between output and expected value via embeddings.

``hashing`` is a dependency-free, deterministic embedder (signed feature hashing of
word unigrams/bigrams and character trigrams). It captures lexical overlap, not meaning,
but needs no model download, so it works in CI. ``sentence-transformers`` uses a real
embedding model when the optional dependency is installed.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import math
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Protocol

from llm_eval.errors import SuiteError
from llm_eval.results import Score
from llm_eval.scorers.base import ScoreContext, expected_text
from llm_eval.suite import EmbeddingSimilaritySpec

_WORD = re.compile(r"\w+", re.UNICODE)


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashingEmbedder:
    def __init__(self, dims: int = 1024) -> None:
        self.dims = dims

    def _features(self, text: str) -> list[tuple[str, float]]:
        words = [w.casefold() for w in _WORD.findall(text)]
        feats: list[tuple[str, float]] = [(f"w:{w}", 1.0) for w in words]
        feats += [(f"b:{a} {b}", 0.7) for a, b in itertools.pairwise(words)]
        for w in words:
            padded = f"#{w}#"
            feats += [(f"c:{padded[i : i + 3]}", 0.3) for i in range(max(len(padded) - 2, 1))]
        return feats

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dims
            for feat, weight in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
                sign = 1.0 if h & 1 else -1.0
                vec[(h >> 1) % self.dims] += sign * weight
            out.append(vec)
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SuiteError(
                "embedder 'sentence-transformers' needs: uv pip install sentence-transformers"
            ) from exc
        self.model: Any = SentenceTransformer(model_name)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]


@lru_cache(maxsize=4)
def get_embedder(kind: str, model_name: str) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 1.0 if na == nb else 0.0
    return dot / (na * nb)


class EmbeddingSimilarityScorer:
    def __init__(self, spec: EmbeddingSimilaritySpec, embedder: Embedder | None = None) -> None:
        self.spec = spec
        self.key = spec.key
        self.weight = spec.weight
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder(self.spec.embedder, self.spec.embedder_model)
        return self._embedder

    async def score(self, ctx: ScoreContext) -> Score:
        exp = expected_text(ctx.expected)
        if exp is None:
            return Score(value=0.0, passed=False, reason="case has no expected value")
        a, b = await asyncio.to_thread(self.embedder.embed, [ctx.output, exp])
        sim = cosine(a, b)
        value = max(0.0, min(1.0, sim))
        passed = sim >= self.spec.threshold
        return Score(
            value=value,
            passed=passed,
            reason=f"cosine {sim:.3f} {'>=' if passed else '<'} {self.spec.threshold}",
            details={"similarity": sim},
        )
