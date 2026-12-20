"""Eval suite definition: the YAML schema, loading and validation.

A suite is the cross product ``prompts x models x dataset cases``; every cell output is
scored by every scorer. See ``examples/suites`` for complete files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from llm_eval.errors import SuiteError
from llm_eval.pricing import Price

_VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\}\}")
_ID_RE = r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- dataset


class Case(_Strict):
    id: str = Field(pattern=_ID_RE)
    vars: dict[str, Any] = Field(default_factory=dict)
    expected: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Dataset(_Strict):
    path: str | None = None
    cases: list[Case] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_source(self) -> Dataset:
        if self.path and self.cases:
            raise ValueError("dataset: give either `path` or inline `cases`, not both")
        if not self.path and not self.cases:
            raise ValueError("dataset: needs `path` or at least one inline case")
        return self


# --------------------------------------------------------------------------- prompts / models


class PromptSpec(_Strict):
    id: str = Field(pattern=_ID_RE)
    template: str
    system: str | None = None

    def variables(self) -> set[str]:
        names = set(_VAR_RE.findall(self.template))
        if self.system:
            names |= set(_VAR_RE.findall(self.system))
        return names


class AnthropicModelSpec(_Strict):
    id: str = Field(pattern=_ID_RE)
    provider: Literal["anthropic"]
    model: str
    max_tokens: int = Field(default=1024, ge=1, le=128_000)
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    # Off by default for models under test: a server-side fallback would silently swap
    # the model being evaluated. Set to "default" to opt in.
    fallbacks: Literal["default"] | None = None
    pricing: Price | None = Field(
        default=None, description="Override the built-in price table for this model"
    )


class MockModelSpec(_Strict):
    """Deterministic offline model, for demos, tests and CI without an API key.

    ``mode``: ``expected`` echoes the case's expected value, ``echo`` returns the rendered
    prompt, ``static`` returns ``text``. ``responses`` overrides the output per case id.
    ``noise_rate`` simulates a non-deterministic model (reproducibly) for ``repeats`` demos.
    """

    id: str = Field(pattern=_ID_RE)
    provider: Literal["mock"]
    mode: Literal["expected", "echo", "static"] = "expected"
    text: str = ""
    responses: dict[str, str] = Field(default_factory=dict)
    latency_ms: float = Field(default=0.0, ge=0)
    noise_rate: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Chance (per case and repeat) of answering `noise_text` instead",
    )
    noise_text: str = "I'm not sure."
    noise_seed: int = 0
    pricing: Price | None = Field(
        default=None, description="Pretend price, so demos and tests can show costs"
    )


ModelSpec = Annotated[AnthropicModelSpec | MockModelSpec, Field(discriminator="provider")]


# --------------------------------------------------------------------------- scorers


class _ScorerBase(_Strict):
    name: str | None = Field(default=None, pattern=_ID_RE)
    weight: float = Field(default=1.0, gt=0)

    @property
    def key(self) -> str:
        return self.name or str(getattr(self, "type"))  # noqa: B009


class ExactMatchSpec(_ScorerBase):
    type: Literal["exact_match"]
    case_sensitive: bool = False
    strip: bool = True


class ContainsSpec(_ScorerBase):
    type: Literal["contains"]
    values: list[str] = Field(default_factory=list)
    mode: Literal["all", "any"] = "all"
    case_sensitive: bool = False
    use_expected: bool = Field(
        default=False, description="Also require the case's expected value (string or list)"
    )


class RegexSpec(_ScorerBase):
    type: Literal["regex"]
    pattern: str
    ignore_case: bool = False
    full_match: bool = False
    negate: bool = False

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:
            raise ValueError(f"invalid regex {v!r}: {exc}") from exc
        return v


class JsonSchemaSpec(_ScorerBase):
    type: Literal["json_schema"]
    json_schema: dict[str, Any] = Field(alias="schema")
    match_expected: bool = Field(
        default=False, description="Also require the parsed JSON to equal the expected value"
    )
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class EmbeddingSimilaritySpec(_ScorerBase):
    type: Literal["embedding_similarity"]
    embedder: Literal["hashing", "sentence-transformers"] = "hashing"
    embedder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    threshold: float = Field(default=0.8, ge=-1, le=1)


class LLMJudgeSpec(_ScorerBase):
    type: Literal["llm_judge"]
    rubric: str
    model: str | None = Field(default=None, description="Defaults to LLM_EVAL_JUDGE_MODEL")
    pass_score: int = Field(default=4, ge=1, le=5)
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    include_expected: bool = True


class PythonScorerSpec(_ScorerBase):
    """``function: package.module:func`` taking ``ScoreContext`` returning ``Score``/float/bool."""

    type: Literal["python"]
    function: str = Field(pattern=r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")
    params: dict[str, Any] = Field(default_factory=dict)


ScorerSpec = Annotated[
    ExactMatchSpec
    | ContainsSpec
    | RegexSpec
    | JsonSchemaSpec
    | EmbeddingSimilaritySpec
    | LLMJudgeSpec
    | PythonScorerSpec,
    Field(discriminator="type"),
]


# --------------------------------------------------------------------------- thresholds


class Thresholds(_Strict):
    max_drop: float = Field(
        default=0.05, ge=0, le=1, description="Fail when a scorer's mean drops by more than this"
    )
    min_score: dict[str, float] = Field(
        default_factory=dict, description="Absolute floor per scorer key (0..1)"
    )
    require_significant: bool = Field(
        default=False,
        description="Only flag a drop when the paired bootstrap 95% CI excludes zero",
    )
    max_cost_usd: float | None = Field(
        default=None, ge=0, description="Fail when the run's estimated spend exceeds this (USD)"
    )
    max_flaky_rate: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="With repeats: fail when more than this share of a cell's cases are flaky",
    )


# --------------------------------------------------------------------------- suite


class Suite(_Strict):
    name: str = Field(pattern=_ID_RE)
    description: str = ""
    dataset: Dataset
    prompts: list[PromptSpec] = Field(min_length=1)
    models: list[ModelSpec] = Field(min_length=1)
    scorers: list[ScorerSpec] = Field(min_length=1)
    thresholds: Thresholds = Field(default_factory=Thresholds)
    repeats: int = Field(
        default=1,
        ge=1,
        le=50,
        description="Samples per case: run every cell N times to measure non-determinism",
    )

    @model_validator(mode="after")
    def _unique_ids(self) -> Suite:
        for label, ids in (
            ("prompt", [p.id for p in self.prompts]),
            ("model", [m.id for m in self.models]),
            ("scorer", [s.key for s in self.scorers]),
            ("case", [c.id for c in self.dataset.cases]),
        ):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            if dupes:
                raise ValueError(f"duplicate {label} id(s): {', '.join(dupes)}")
        return self

    def config_hash(self) -> str:
        """Stable hash of the resolved suite: runs with the same hash are comparable."""
        data = self.model_dump(mode="json", by_alias=True)
        # Prices and budgets do not change what the models produce, so they stay out of the
        # hash: editing a price must not make otherwise identical runs incomparable.
        for model in data["models"]:
            model.pop("pricing", None)
        # Keep pre-``repeats`` hashes stable: a single sample is the old behaviour.
        if data.get("repeats") == 1:
            data.pop("repeats", None)
        for optional in ("max_cost_usd", "max_flaky_rate"):
            if data["thresholds"].get(optional) is None:
                data["thresholds"].pop(optional, None)
        payload = json.dumps(data, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def select(
        self,
        models: list[str] | None = None,
        prompts: list[str] | None = None,
        repeats: int | None = None,
    ) -> Suite:
        """Return a copy restricted to the given model / prompt ids (and, optionally, with a
        different number of repeats per case)."""
        update: dict[str, Any] = {}
        if repeats is not None:
            if not 1 <= repeats <= 50:
                raise SuiteError("repeats must be between 1 and 50")
            update["repeats"] = repeats
        if models:
            unknown = set(models) - {m.id for m in self.models}
            if unknown:
                raise SuiteError(f"unknown model id(s): {', '.join(sorted(unknown))}")
            update["models"] = [m for m in self.models if m.id in models]
        if prompts:
            unknown = set(prompts) - {p.id for p in self.prompts}
            if unknown:
                raise SuiteError(f"unknown prompt id(s): {', '.join(sorted(unknown))}")
            update["prompts"] = [p for p in self.prompts if p.id in prompts]
        return self.model_copy(update=update)


# --------------------------------------------------------------------------- templating


def _lookup(vars_: dict[str, Any], dotted: str) -> Any:
    cur: Any = vars_
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(dotted)
    return cur


def render(template: str, case: Case) -> str:
    """Substitute ``{{var}}`` (dotted paths allowed) from case vars; ``{{expected}}`` too."""
    scope = {"expected": case.expected, **case.vars}

    def repl(m: re.Match[str]) -> str:
        try:
            value = _lookup(scope, m.group(1))
        except KeyError:
            raise SuiteError(
                f"case {case.id!r}: template variable {m.group(1)!r} missing"
            ) from None
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return "" if value is None else str(value)

    return _VAR_RE.sub(repl, template)


# --------------------------------------------------------------------------- loading


def _load_cases(path: Path) -> list[Case]:
    if not path.is_file():
        raise SuiteError(f"dataset file not found: {path}")
    suffix = path.suffix.lower()
    rows: list[dict[str, Any]]
    try:
        if suffix == ".jsonl":
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        elif suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            rows = data if isinstance(data, list) else data.get("cases", [])
        elif suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            rows = data if isinstance(data, list) else (data or {}).get("cases", [])
        elif suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as fh:
                rows = []
                for i, row in enumerate(csv.DictReader(fh)):
                    case_id = row.pop("id", None) or f"row-{i + 1}"
                    expected = row.pop("expected", None)
                    rows.append({"id": case_id, "vars": row, "expected": expected})
        else:
            raise SuiteError(f"unsupported dataset format {suffix!r} (use jsonl/json/yaml/csv)")
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise SuiteError(f"cannot parse dataset {path}: {exc}") from exc
    cases: list[Case] = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise SuiteError(f"{path}: row {i + 1} is not an object")
        row = dict(row)
        row.setdefault("id", f"row-{i + 1}")
        row["id"] = str(row["id"])
        try:
            cases.append(Case.model_validate(row))
        except ValidationError as exc:
            raise SuiteError(f"{path}: row {i + 1}: {exc}") from exc
    return cases


def _format_validation(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        lines.append(f"  {loc}: {err['msg']}")
    return "\n".join(lines)


def parse_suite(data: Any, base_dir: Path | None = None) -> Suite:
    """Validate raw suite data; resolve ``dataset.path`` relative to ``base_dir``."""
    if not isinstance(data, dict):
        raise SuiteError("suite must be a mapping")
    data = dict(data)
    dataset = data.get("dataset")
    if isinstance(dataset, dict) and dataset.get("path"):
        if dataset.get("cases"):
            raise SuiteError("dataset: give either `path` or inline `cases`, not both")
        if base_dir is None:
            raise SuiteError("dataset.path needs a suite file location to resolve against")
        cases = _load_cases((base_dir / str(dataset["path"])).resolve())
        data["dataset"] = {"cases": [c.model_dump() for c in cases]}
    try:
        suite = Suite.model_validate(data)
    except ValidationError as exc:
        raise SuiteError("invalid suite:\n" + _format_validation(exc)) from exc
    _check_variables(suite)
    return suite


def _check_variables(suite: Suite) -> None:
    for prompt in suite.prompts:
        for var in sorted(prompt.variables()):
            root = var.split(".")[0]
            if root == "expected":
                continue
            missing = [c.id for c in suite.dataset.cases if root not in c.vars]
            if missing:
                shown = ", ".join(missing[:5]) + ("..." if len(missing) > 5 else "")
                raise SuiteError(
                    f"prompt {prompt.id!r} uses {{{{{var}}}}} but case(s) {shown} lack it"
                )


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SuiteError(f"suite file not found: {path}") from None
    except yaml.YAMLError as exc:
        raise SuiteError(f"cannot parse {path}: {exc}") from exc
    return parse_suite(raw, base_dir=path.parent)
