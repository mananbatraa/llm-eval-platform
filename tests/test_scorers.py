from __future__ import annotations

import json

import httpx2
import pytest
from pydantic import TypeAdapter

from llm_eval.errors import ProviderError, SuiteError
from llm_eval.scorers import ScoreContext, build_scorer
from llm_eval.scorers.embedding import (
    EmbeddingSimilarityScorer,
    HashingEmbedder,
    cosine,
    get_embedder,
)
from llm_eval.scorers.json_schema import extract_json
from llm_eval.scorers.llm_judge import LLMJudgeScorer, build_judge_prompt
from llm_eval.suite import Case, EmbeddingSimilaritySpec, LLMJudgeSpec, ScorerSpec

from .conftest import message_json

spec_adapter: TypeAdapter[ScorerSpec] = TypeAdapter(ScorerSpec)


def ctx(output: str, expected=None, vars=None) -> ScoreContext:
    return ScoreContext(
        case=Case(id="c1", vars=vars or {}, expected=expected),
        output=output,
        rendered_prompt="Q?",
        prompt_id="p",
        model_id="m",
    )


async def score(spec: dict, output: str, expected=None):
    return await build_scorer(spec_adapter.validate_python(spec)).score(ctx(output, expected))


# ------------------------------------------------------------------- exact / contains / regex


@pytest.mark.parametrize(
    ("spec", "output", "expected", "passed"),
    [
        ({}, "Billing", "billing", True),
        ({}, "  billing \n", "billing", True),
        ({"case_sensitive": True}, "Billing", "billing", False),
        ({"strip": False}, "billing ", "billing", False),
        ({}, "bug", "billing", False),
        ({}, "42", 42, True),
    ],
)
async def test_exact_match(spec, output, expected, passed):
    s = await score({"type": "exact_match", **spec}, output, expected)
    assert s.passed is passed
    assert s.value == (1.0 if passed else 0.0)


async def test_exact_match_without_expected_fails():
    s = await score({"type": "exact_match"}, "x", None)
    assert not s.passed
    assert "no expected" in s.reason


async def test_contains_all_partial_credit():
    s = await score({"type": "contains", "values": ["GET", "PUT", "PATCH"]}, "get and put", None)
    assert s.value == pytest.approx(2 / 3)
    assert not s.passed
    assert s.details["missing"] == ["PATCH"]


async def test_contains_any_and_expected_list():
    s = await score({"type": "contains", "values": ["x", "put"], "mode": "any"}, "PUT", None)
    assert s.passed
    s = await score({"type": "contains", "use_expected": True}, "a b", ["a", "b"])
    assert s.passed
    s = await score({"type": "contains", "use_expected": True, "case_sensitive": True}, "A", "a")
    assert not s.passed
    s = await score({"type": "contains"}, "a", None)
    assert "nothing to look for" in s.reason


@pytest.mark.parametrize(
    ("spec", "output", "passed"),
    [
        ({"pattern": r"\d+"}, "order 42", True),
        ({"pattern": r"\d+", "full_match": True}, "order 42", False),
        ({"pattern": "^yes$", "ignore_case": True}, " YES ", True),
        ({"pattern": "sorry", "negate": True}, "Sorry, I can't", True),
        ({"pattern": "sorry", "negate": True, "ignore_case": True}, "Sorry, I can't", False),
    ],
)
async def test_regex(spec, output, passed):
    s = await score({"type": "regex", **spec}, output)
    assert s.passed is passed


# ------------------------------------------------------------------- json schema

SCHEMA = {
    "type": "object",
    "required": ["total"],
    "properties": {"total": {"type": "number"}},
}


@pytest.mark.parametrize(
    ("text", "value"),
    [('{"a": 1}', {"a": 1}), ('```json\n{"a": 1}\n```', {"a": 1}), ("```\n[1]\n```", [1])],
)
def test_extract_json(text, value):
    assert extract_json(text) == value


async def test_json_schema_valid_invalid_and_unparseable():
    spec = {"type": "json_schema", "schema": SCHEMA}
    assert (await score(spec, '{"total": 3}')).passed
    bad = await score(spec, '{"total": "3"}')
    assert not bad.passed
    assert bad.reason.startswith("total:")
    missing = await score(spec, "{}")
    assert "<root>" in missing.reason
    garbage = await score(spec, "here you go: {")
    assert "not valid JSON" in garbage.reason


async def test_json_schema_match_expected():
    spec = {"type": "json_schema", "schema": SCHEMA, "match_expected": True}
    assert (await score(spec, '{"total": 3}', {"total": 3})).passed
    assert (await score(spec, '{"total": 3}', '{"total": 3}')).passed
    assert not (await score(spec, '{"total": 4}', {"total": 3})).passed
    assert "not JSON" in (await score(spec, '{"total": 3}', "nope")).reason


def test_json_schema_invalid_schema_rejected():
    with pytest.raises(SuiteError, match="invalid JSON schema"):
        build_scorer(
            spec_adapter.validate_python({"type": "json_schema", "schema": {"type": "nope"}})
        )


# ------------------------------------------------------------------- embeddings


def test_hashing_embedder_properties():
    e = HashingEmbedder(dims=256)
    a, b, c, d = e.embed(["the cat sat", "The cat sat!", "quantum chromodynamics", ""])
    assert cosine(a, b) == pytest.approx(1.0)
    assert cosine(a, c) < 0.3
    assert cosine(d, d) == 1.0
    assert cosine(a, d) == 0.0
    assert e.embed(["x"]) == e.embed(["x"])  # deterministic


async def test_embedding_similarity_scores_and_threshold():
    spec = EmbeddingSimilaritySpec(type="embedding_similarity", threshold=0.6)
    s = EmbeddingSimilarityScorer(spec)
    close = await s.score(
        ctx(
            "Not Found: the server cannot find the resource",
            "The server cannot find the requested resource (Not Found).",
        )
    )
    far = await s.score(ctx("Bananas are yellow", "The server cannot find the requested resource."))
    assert close.passed
    assert close.details["similarity"] > far.details["similarity"]
    assert not far.passed
    assert 0 <= far.value <= 1
    assert not (await s.score(ctx("x", None))).passed


async def test_embedding_uses_injected_embedder():
    class Fixed:
        def embed(self, texts):
            return [[1.0, 0.0], [-1.0, 0.0]]

    spec = EmbeddingSimilaritySpec(type="embedding_similarity", threshold=0.0)
    s = await EmbeddingSimilarityScorer(spec, embedder=Fixed()).score(ctx("a", "b"))
    assert s.value == 0.0  # clipped
    assert s.details["similarity"] == -1.0
    assert not s.passed


def test_sentence_transformers_missing_dependency_is_a_suite_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("no module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    get_embedder.cache_clear()
    with pytest.raises(SuiteError, match="sentence-transformers"):
        get_embedder("sentence-transformers", "m")


# ------------------------------------------------------------------- llm judge


def judge_spec(**kw) -> LLMJudgeSpec:
    return LLMJudgeSpec(type="llm_judge", rubric="Be correct.", **kw)


async def test_llm_judge_request_shape_and_verdict(fake_anthropic):
    fake = fake_anthropic(
        lambda body, req: httpx2.Response(
            200, json=message_json(json.dumps({"reasoning": "Accurate.", "score": 4}))
        )
    )
    scorer = LLMJudgeScorer(judge_spec(), fake.client(), "claude-opus-5-5")
    s = await scorer.score(ctx("404 means not found", "Not Found"))
    assert s.value == pytest.approx(0.75)
    assert s.passed
    assert s.reason == "Accurate."
    assert s.details == {
        "raw_score": 4,
        "judge_model": "claude-opus-5-5",
        "input_tokens": 12,
        "output_tokens": 4,
    }

    body = fake.requests[0]
    assert body["model"] == "claude-opus-5-5"
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["output_config"]["format"]["schema"]["properties"]["score"]["enum"] == [
        1,
        2,
        3,
        4,
        5,
    ]
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in fake.headers[0]["anthropic-beta"]
    assert "temperature" not in body
    assert "thinking" not in body
    prompt = body["messages"][0]["content"]
    assert "<output>\n404 means not found\n</output>" in prompt
    assert "<reference>\nNot Found\n</reference>" in prompt


async def test_llm_judge_model_override_and_no_reference(fake_anthropic):
    fake = fake_anthropic(
        lambda body, req: httpx2.Response(
            200, json=message_json('{"reasoning": "meh", "score": 2}')
        )
    )
    scorer = LLMJudgeScorer(
        judge_spec(model="claude-sonnet-5-5", include_expected=False, pass_score=2),
        fake.client(),
        "claude-opus-5-5",
    )
    s = await scorer.score(ctx("x", "ref"))
    assert fake.requests[0]["model"] == "claude-sonnet-5-5"
    assert "<reference>" not in fake.requests[0]["messages"][0]["content"]
    assert s.passed
    assert s.value == 0.25


def test_judge_prompt_serialises_structured_reference():
    prompt = build_judge_prompt(judge_spec(), ctx("o", {"a": 1}))
    assert '<reference>\n{"a": 1}\n</reference>' in prompt


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (
            message_json(
                "",
                stop_reason="refusal",
                stop_details={"type": "refusal", "category": "cyber", "explanation": None},
            ),
            "refused.*cyber",
        ),
        (message_json('{"reasoning": "x"', stop_reason="max_tokens"), "ran out of tokens"),
        (message_json("not json"), "unreadable verdict"),
        (message_json('{"reasoning": "x", "score": 9}'), "outside 1..5"),
    ],
)
async def test_llm_judge_failures(fake_anthropic, response, error):
    fake = fake_anthropic(lambda body, req: httpx2.Response(200, json=response))
    scorer = LLMJudgeScorer(judge_spec(), fake.client(), "claude-opus-5-5")
    with pytest.raises(ProviderError, match=error):
        await scorer.score(ctx("x"))


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (401, "authentication"),
        (404, "unknown model"),
        (429, "rate limited"),
        (400, "bad request"),
        (529, "API error 529"),
    ],
)
async def test_llm_judge_http_errors(fake_anthropic, status, error):
    fake = fake_anthropic(
        lambda body, req: httpx2.Response(
            status, json={"type": "error", "error": {"type": "x", "message": "boom"}}
        )
    )
    scorer = LLMJudgeScorer(judge_spec(), fake.client(), "claude-opus-5-5")
    with pytest.raises(ProviderError, match=error):
        await scorer.score(ctx("x"))


def test_build_scorer_uses_client_factory(fake_anthropic):
    fake = fake_anthropic(lambda b, r: httpx2.Response(200, json=message_json()))
    scorer = build_scorer(
        spec_adapter.validate_python({"type": "llm_judge", "rubric": "r"}),
        client_factory=fake.client,
        judge_model="claude-haiku-5-5",
    )
    assert isinstance(scorer, LLMJudgeScorer)
    assert scorer.model == "claude-haiku-5-5"


# ------------------------------------------------------------------- python


@pytest.mark.parametrize(
    ("function", "params", "value", "passed"),
    [
        ("tests.helpers_scorer:length_ok", {"max_len": 3}, 1.0, True),
        ("tests.helpers_scorer:length_ok", {"max_len": 1}, 0.0, False),
        ("tests.helpers_scorer:half", {}, 0.5, True),
        ("tests.helpers_scorer:as_dict", {}, 0.25, False),
        ("tests.helpers_scorer:as_score", {}, 1.0, True),
    ],
)
async def test_python_scorer(function, params, value, passed):
    s = await score({"type": "python", "function": function, "params": params}, "abc")
    assert (s.value, s.passed) == (value, passed)


async def test_python_scorer_bad_return_and_bad_import():
    with pytest.raises(TypeError, match="expected Score"):
        await score({"type": "python", "function": "tests.helpers_scorer:bad"}, "x")
    with pytest.raises(SuiteError, match="cannot import"):
        build_scorer(spec_adapter.validate_python({"type": "python", "function": "nope.mod:f"}))
    with pytest.raises(SuiteError, match="not a callable"):
        build_scorer(
            spec_adapter.validate_python(
                {"type": "python", "function": "tests.helpers_scorer:NOT_CALLABLE"}
            )
        )
