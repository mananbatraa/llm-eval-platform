from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from llm_eval.errors import SuiteError
from llm_eval.results import Score
from llm_eval.scorers.base import ScoreContext, binary
from llm_eval.suite import JsonSchemaSpec

_FENCE = re.compile(r"^```(?:json)?\s*\n(.*?)\n?```\s*$", re.DOTALL)


def extract_json(text: str) -> Any:
    """Parse JSON from a model output, tolerating a surrounding ```json fence."""
    stripped = text.strip()
    m = _FENCE.match(stripped)
    if m:
        stripped = m.group(1)
    return json.loads(stripped)


class JsonSchemaScorer:
    def __init__(self, spec: JsonSchemaSpec) -> None:
        self.spec = spec
        self.key = spec.key
        self.weight = spec.weight
        try:
            Draft202012Validator.check_schema(spec.json_schema)
        except SchemaError as exc:
            raise SuiteError(f"scorer {self.key!r}: invalid JSON schema: {exc.message}") from exc
        self.validator = Draft202012Validator(spec.json_schema)

    async def score(self, ctx: ScoreContext) -> Score:
        try:
            data = extract_json(ctx.output)
        except json.JSONDecodeError as exc:
            return binary(False, f"not valid JSON: {exc.msg} at char {exc.pos}")
        errors = sorted(self.validator.iter_errors(data), key=lambda e: list(e.path))
        if errors:
            first = errors[0]
            where = "/".join(str(p) for p in first.path) or "<root>"
            return binary(False, f"{where}: {first.message}", n_errors=len(errors))
        if self.spec.match_expected:
            expected = ctx.expected
            if isinstance(expected, str):
                try:
                    expected = json.loads(expected)
                except json.JSONDecodeError:
                    return binary(False, "expected value is not JSON")
            if data != expected:
                return binary(False, "valid, but differs from expected")
        return binary(True, "valid")
