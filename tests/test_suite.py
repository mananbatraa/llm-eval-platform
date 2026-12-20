from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from llm_eval.errors import SuiteError
from llm_eval.suite import Case, load_suite, parse_suite, render

from .conftest import EXAMPLES

BASE = {
    "name": "demo",
    "dataset": {"cases": [{"id": "a", "vars": {"q": "hi"}, "expected": "x"}]},
    "prompts": [{"id": "p", "template": "Q: {{q}}"}],
    "models": [{"id": "m", "provider": "mock"}],
    "scorers": [{"type": "exact_match"}],
}


def with_(**kw):
    d = json.loads(json.dumps(BASE))
    d.update(kw)
    return d


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.yaml")), ids=lambda p: p.name)
def test_examples_are_valid(path: Path):
    suite = load_suite(path)
    assert suite.dataset.cases
    assert len(suite.config_hash()) == 16


def test_dataset_path_is_resolved_relative_to_suite():
    suite = load_suite(EXAMPLES / "ticket-triage.yaml")
    assert len(suite.dataset.cases) == 12
    assert suite.dataset.cases[0].vars["ticket"].startswith("I was charged")


def test_render_supports_dotted_paths_json_and_expected():
    case = Case(id="c", vars={"user": {"name": "Ana"}, "tags": ["a", "b"]}, expected="E")
    assert render("{{ user.name }} {{tags}} {{expected}}", case) == 'Ana ["a", "b"] E'


def test_render_missing_variable_raises():
    with pytest.raises(SuiteError, match="missing"):
        render("{{nope}}", Case(id="c"))


def test_missing_template_variable_is_caught_at_load():
    data = with_(prompts=[{"id": "p", "template": "{{q}} {{context}}"}])
    with pytest.raises(SuiteError, match=r"\{\{context\}\}"):
        parse_suite(data)


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        (
            {"models": [{"id": "m", "provider": "mock"}, {"id": "m", "provider": "mock"}]},
            "duplicate model",
        ),
        ({"scorers": [{"type": "exact_match"}, {"type": "exact_match"}]}, "duplicate scorer"),
        ({"scorers": [{"type": "regex", "pattern": "("}]}, "invalid regex"),
        ({"scorers": [{"type": "nope"}]}, "scorers.0"),
        ({"models": [{"id": "m", "provider": "anthropic"}]}, "model"),
        ({"prompts": []}, "prompts"),
        ({"dataset": {"cases": []}}, "dataset"),
        ({"surprise": 1}, "surprise"),
        (
            {"models": [{"id": "m", "provider": "anthropic", "model": "x", "temperature": 0.2}]},
            "temperature",
        ),
    ],
)
def test_invalid_suites(patch, message):
    with pytest.raises(SuiteError, match=message):
        parse_suite(with_(**patch))


def test_dataset_path_and_cases_are_exclusive(tmp_path: Path):
    data = with_(dataset={"path": "x.jsonl", "cases": BASE["dataset"]["cases"]})
    (tmp_path / "x.jsonl").write_text('{"id": "a", "vars": {"q": "1"}}\n')
    with pytest.raises(SuiteError, match="not both"):
        parse_suite(data, base_dir=tmp_path)


@pytest.mark.parametrize("fmt", ["jsonl", "json", "yaml", "csv"])
def test_dataset_formats(tmp_path: Path, fmt: str):
    rows = [
        {"id": "r1", "vars": {"q": "one"}, "expected": "1"},
        {"id": "r2", "vars": {"q": "two"}, "expected": "2"},
    ]
    f = tmp_path / f"data.{fmt}"
    if fmt == "jsonl":
        f.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    elif fmt == "json":
        f.write_text(json.dumps({"cases": rows}))
    elif fmt == "yaml":
        f.write_text(yaml.safe_dump(rows))
    else:
        f.write_text("id,q,expected\nr1,one,1\nr2,two,2\n")
    suite = parse_suite(with_(dataset={"path": f.name}), base_dir=tmp_path)
    assert [c.id for c in suite.dataset.cases] == ["r1", "r2"]
    assert suite.dataset.cases[1].vars == {"q": "two"}
    assert suite.dataset.cases[1].expected == "2"


def test_dataset_rows_get_default_ids(tmp_path: Path):
    (tmp_path / "d.jsonl").write_text('{"vars": {"q": "a"}}\n{"vars": {"q": "b"}}\n')
    suite = parse_suite(with_(dataset={"path": "d.jsonl"}), base_dir=tmp_path)
    assert [c.id for c in suite.dataset.cases] == ["row-1", "row-2"]


def test_bad_dataset_file(tmp_path: Path):
    (tmp_path / "d.txt").write_text("x")
    with pytest.raises(SuiteError, match="unsupported"):
        parse_suite(with_(dataset={"path": "d.txt"}), base_dir=tmp_path)
    with pytest.raises(SuiteError, match="not found"):
        parse_suite(with_(dataset={"path": "missing.jsonl"}), base_dir=tmp_path)
    (tmp_path / "bad.jsonl").write_text("{not json\n")
    with pytest.raises(SuiteError, match="cannot parse"):
        parse_suite(with_(dataset={"path": "bad.jsonl"}), base_dir=tmp_path)


def test_load_suite_errors(tmp_path: Path):
    with pytest.raises(SuiteError, match="not found"):
        load_suite(tmp_path / "nope.yaml")
    (tmp_path / "s.yaml").write_text("name: [unclosed")
    with pytest.raises(SuiteError, match="cannot parse"):
        load_suite(tmp_path / "s.yaml")


def test_config_hash_is_stable_and_sensitive():
    a, b = parse_suite(with_()), parse_suite(with_())
    assert a.config_hash() == b.config_hash()
    c = parse_suite(with_(prompts=[{"id": "p", "template": "Question: {{q}}"}]))
    assert c.config_hash() != a.config_hash()


def test_select_filters_and_rejects_unknown_ids():
    suite = load_suite(EXAMPLES / "ticket-triage.yaml")
    only = suite.select(models=["candidate"])
    assert [m.id for m in only.models] == ["candidate"]
    with pytest.raises(SuiteError, match="unknown model"):
        suite.select(models=["gpt"])
    with pytest.raises(SuiteError, match="unknown prompt"):
        suite.select(prompts=["v9"])
