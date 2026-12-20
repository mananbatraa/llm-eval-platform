from __future__ import annotations

import asyncio
import hashlib
import json
import time

from llm_eval.providers.base import Completion, CompletionRequest
from llm_eval.suite import MockModelSpec


class MockProvider:
    """Deterministic provider used for demos, tests and API-key-free CI."""

    def __init__(self, spec: MockModelSpec) -> None:
        self.spec = spec

    def _noisy(self, request: CompletionRequest) -> bool:
        """Deterministic pseudo-randomness: the same (seed, case, sample) always agrees, so
        flaky demo runs are reproducible."""
        if self.spec.noise_rate <= 0:
            return False
        digest = hashlib.sha256(
            f"{self.spec.noise_seed}:{request.case_id}:{request.sample}".encode()
        ).digest()
        return int.from_bytes(digest[:8], "big") / 2**64 < self.spec.noise_rate

    async def complete(self, request: CompletionRequest) -> Completion:
        start = time.perf_counter()
        if self.spec.latency_ms:
            await asyncio.sleep(self.spec.latency_ms / 1000)
        if self._noisy(request):
            text = self.spec.noise_text
        elif request.case_id in self.spec.responses:
            text = self.spec.responses[request.case_id]
        elif self.spec.mode == "echo":
            text = request.prompt
        elif self.spec.mode == "static":
            text = self.spec.text
        elif isinstance(request.expected, str):
            text = request.expected
        elif request.expected is None:
            text = ""
        else:
            text = json.dumps(request.expected)
        return Completion(
            text=text,
            model=f"mock:{self.spec.id}",
            latency_ms=(time.perf_counter() - start) * 1000,
            input_tokens=len(request.prompt.split()),
            output_tokens=len(text.split()),
            stop_reason="end_turn",
        )
