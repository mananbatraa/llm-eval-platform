from __future__ import annotations

import json
import os
import random
from pathlib import Path

import httpx2
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from llm_eval.api import create_app
from llm_eval.calibration import (
    MAX_CUTOFFS,
    Confusion,
    HumanLabel,
    answer_key,
    calibrate,
    cohen_kappa,
    dump_labels,
    gate_failures,
    kappa_ci,
    parse_labels,
    review_items,
    run_scorers,
    strength,
)
from llm_eval.cli import app
from llm_eval.config import Settings, get_settings
from llm_eval.errors import LLMEvalError, NotFoundError
from llm_eval.results import Score
from llm_eval.service import execute
from llm_eval.storage import Repository
from llm_eval.suite import Suite

from .conftest import EXAMPLES, ROOT, make_report, make_result, message_json

LABELS = ROOT / "examples" / "labels" / "support-answers.jsonl"


def judged(case: str, raw: int, *, pass_score: int = 4, output: str | None = None, **kw):
    r = make_result(case, {}, output=output or f"answer {case}", **kw)
    r.scores["judge"] = Score(
        value=(raw - 1) / 4,
        passed=raw >= pass_score,
        reason=f"scored {raw}",
        details={"raw_score": raw, "judge_model": "claude-opus-5-5"},
    )
    return r


def human(result, passed: bool, *, scorer: str = "judge", suite: str = "s", note: str = ""):
    return HumanLabel(
        suite=suite,
        scorer=scorer,
        case_id=result.case_id,
        key=answer_key(result),
        passed=passed,
        note=note,
    )


def run_against(results, verdicts, **kw):
    labels = {x.key: x for x in (human(r, v) for r, v in zip(results, verdicts, strict=False)) if x}
    return calibrate(make_report("r", results), "judge", labels, **kw)


# ------------------------------------------------------------------- statistics


def test_kappa_matches_a_worked_example():
    # Textbook 2x2: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> po 0.7, pe 0.5
    c = Confusion(true_pass=20, false_pass=5, false_fail=10, true_fail=15)
    assert cohen_kappa(c) == pytest.approx(0.4)


@pytest.mark.parametrize(
    ("c", "expected"),
    [
        (Confusion(true_pass=5, true_fail=5), 1.0),
        (Confusion(false_pass=5, false_fail=5), -1.0),
        # 90% raw agreement, yet the scorer passes everything: no skill at all
        (Confusion(true_pass=9, false_pass=1), 0.0),
        (Confusion(true_pass=10), None),
        (Confusion(), None),
    ],
)
def test_kappa_edge_cases(c, expected):
    assert cohen_kappa(c) == (None if expected is None else pytest.approx(expected))


def test_strength_bands():
    got = [strength(k) for k in (None, -0.1, 0.0, 0.1, 0.4, 0.5, 0.8, 0.81)]
    assert got == [
        None, "none", "none", "slight", "fair", "moderate", "substantial", "almost perfect",
    ]  # fmt: skip


def test_kappa_ci_is_reproducible_and_narrows_with_more_labels():
    small = [(1, 0, 0, 0)] * 8 + [(0, 0, 0, 1)] * 8 + [(0, 1, 0, 0)] * 2 + [(0, 0, 1, 0)] * 2
    low, high = kappa_ci(small)
    assert (low, high) == kappa_ci(small)
    assert low < 0.6 < high
    low_big, high_big = kappa_ci(small * 10)
    assert high_big - low_big < (high - low) / 2
    assert kappa_ci([(1, 0, 0, 0)]) is None


def test_kappa_ci_does_not_treat_repeats_as_new_evidence():
    # The same 20 answers graded once or ten times each hold the same human information.
    once = [(1, 0, 0, 0)] * 8 + [(0, 0, 0, 1)] * 8 + [(0, 1, 0, 0)] * 2 + [(0, 0, 1, 0)] * 2
    ten_times = [tuple(10 * x for x in c) for c in once]
    assert kappa_ci(ten_times) == pytest.approx(kappa_ci(once))


def test_kappa_ci_covers_the_true_value():
    """Simulated judge that is right 85% of the time on balanced answers: true kappa 0.7."""
    rng = random.Random(7)
    hits = 0
    trials = 60
    for t in range(trials):
        clusters = []
        for _ in range(100):
            good, right = rng.random() < 0.5, rng.random() < 0.85
            clusters.append((good and right, not good and not right, good and not right,
                             not good and right))  # fmt: skip
        low, high = kappa_ci([tuple(map(int, c)) for c in clusters], samples=400, seed=t)
        hits += low <= 0.7 <= high
    assert hits / trials >= 0.85


# ------------------------------------------------------------------- calibrate


def test_calibrate_counts_rates_and_disagreements():
    results = [judged("a", 5), judged("b", 4), judged("c", 2), judged("d", 1), judged("e", 5)]
    cal = run_against(results, [True, False, True, False])  # e stays unlabelled
    assert (cal.n_answers, cal.n_labels, cal.n_judgements) == (5, 4, 4)
    assert cal.is_judge
    assert cal.confusion == Confusion(true_pass=1, false_pass=1, false_fail=1, true_fail=1)
    assert cal.agreement == 0.5
    assert cal.kappa == pytest.approx(0)
    assert (cal.false_pass_rate, cal.false_fail_rate) == (0.5, 0.5)
    # wrongly passed answers come first: a gate would miss those
    assert [(d.case_id, d.scorer_passed) for d in cal.disagreements] == [("b", True), ("c", False)]


def test_calibrate_suggests_a_better_pass_mark():
    # People accept 3s, the judge's pass mark is 4.
    results = [judged(f"c{i}", raw) for i, raw in enumerate([5, 5, 4, 3, 3, 3, 2, 2, 1, 1])]
    cal = run_against(results, [True] * 6 + [False] * 4)
    assert [c.raw_score for c in cal.cutoffs] == [2, 3, 4, 5]
    assert [c.raw_score for c in cal.cutoffs if c.current] == [4]
    assert cal.suggested_cutoff.raw_score == 3
    assert cal.suggested_cutoff.kappa == pytest.approx(1)
    # ...and nothing is suggested once the pass mark is already the best one
    better = [judged(f"c{i}", raw, pass_score=3) for i, raw in enumerate([5, 4, 3, 2, 1])]
    assert run_against(better, [True, True, True, False, False]).suggested_cutoff is None


def test_continuous_scorers_get_a_bounded_table_that_keeps_current_and_best():
    results = []
    for i in range(200):
        r = make_result(f"c{i:03}", {}, output=str(i))
        r.scores["judge"] = Score(value=i / 200, passed=i >= 153)
        results.append(r)
    cal = run_against(results, [i >= 77 for i in range(200)])
    assert len(cal.cutoffs) <= MAX_CUTOFFS + 2
    assert [c.cutoff for c in cal.cutoffs if c.current] == [153 / 200]
    assert cal.suggested_cutoff.cutoff == 77 / 200
    assert cal.suggested_cutoff in cal.cutoffs
    assert not cal.is_judge
    assert all(c.raw_score is None for c in cal.cutoffs)


def test_failed_gradings_and_model_errors_are_not_judgements():
    crashed = judged("b", 1)
    crashed.scores["judge"] = Score(value=0, passed=False, details={"error": True})
    failed = judged("c", 1, error="model timed out")
    results = [judged("a", 5), crashed, failed, judged("d", 1)]
    cal = run_against(results, [True, True, True, False])
    assert (cal.n_answers, cal.n_labels, cal.n_scorer_errors) == (3, 2, 1)
    assert cal.kappa == 1


def test_repeated_answers_share_one_label():
    same = [judged("a", raw, output="x", repeat=i) for i, raw in enumerate([5, 2, 5])]
    other = judged("b", 1)
    cal = run_against([*same, other], [True, True, True, False])
    assert (cal.n_answers, cal.n_labels, cal.n_judgements) == (2, 2, 4)
    assert cal.confusion.false_fail == 1
    assert cal.disagreements[0].repeat == 1


def test_no_labels_and_unknown_scorer():
    report = make_report("r", [judged("a", 5)])
    cal = calibrate(report, "judge", {})
    assert (cal.n_labels, cal.kappa, cal.agreement, cal.cutoffs) == (0, None, None, [])
    with pytest.raises(LLMEvalError, match="no scorer 'nope' \\(scorers: judge\\)"):
        calibrate(report, "nope", {})


def test_answer_key_covers_what_a_grader_sees():
    base = judged("a", 5)
    assert answer_key(base) == answer_key(judged("a", 1, model="other", repeat=3))
    for change in ({"output": "z"}, {"expected": {"x": 1}}, {"rendered_prompt": "Q"},
                   {"case_id": "b"}):  # fmt: skip
        assert answer_key(base.model_copy(update=change)) != answer_key(base)


def test_judges_are_listed_first_and_queue_order_ignores_the_input_order():
    results = [judged(f"c{i}", 5) for i in range(30)]
    for r in results:
        r.scores["acc"] = Score(value=1, passed=True)
    report = make_report("r", results)
    assert run_scorers(report) == ["judge", "acc"]
    order = [i.results[0].case_id for i in review_items(report, "judge")]
    assert order != [r.case_id for r in results]
    shuffled = make_report("r", results[::-1])
    assert [i.results[0].case_id for i in review_items(shuffled, "judge")] == order


def test_gate():
    cal = run_against([judged("a", 5), judged("b", 1), judged("c", 5)], [True, False, False])
    assert gate_failures(cal, min_kappa=0.3, min_labels=3) == []
    assert gate_failures(cal, min_kappa=0.9, min_labels=5) == [
        "judge: only 3 labelled answers (need 5)",
        "judge: kappa 0.40 is below 0.90",
    ]
    one_sided = run_against([judged("a", 5), judged("b", 5)], [True, True])
    assert "undefined" in gate_failures(one_sided, min_kappa=0, min_labels=1)[0]


# ------------------------------------------------------------------- files and storage


def test_label_files_roundtrip_and_reject_bad_lines():
    labels = [human(judged("b", 1), False, note="naïve"), human(judged("a", 5), True)]
    text = dump_labels(labels)
    assert [x.case_id for x in parse_labels(text + "\n\n")] == ["a", "b"]
    assert dump_labels(parse_labels(text)) == text
    with pytest.raises(LLMEvalError, match="f:2: not a valid label"):
        parse_labels(text.splitlines()[0] + "\n{}", source="f")
    with pytest.raises(LLMEvalError, match="f:3: same answer already labelled on line 1"):
        parse_labels(text + text.splitlines()[0], source="f")


def check_label_storage(repo: Repository) -> None:
    a, b = judged("a", 5), judged("b", 1)
    assert repo.save_labels([]) == 0
    assert repo.save_labels([human(a, True), human(b, True), human(a, True, suite="t")]) == 3
    repo.save_labels([human(b, False, note="changed my mind")])
    assert [(x.case_id, x.passed, x.note) for x in repo.labels("s", "judge")] == [
        ("a", True, ""),
        ("b", False, "changed my mind"),
    ]
    assert repo.labels("s", "other") == []
    repo.delete_label("s", "judge", answer_key(a))
    with pytest.raises(NotFoundError):
        repo.delete_label("s", "judge", answer_key(a))
    assert [x.case_id for x in repo.labels("s")] == ["b"]
    assert len(repo.labels("t")) == 1
    repo.delete_label("s", "judge", answer_key(b))
    repo.delete_label("t", "judge", answer_key(a))


def test_label_storage_sqlite(repo):
    check_label_storage(repo)


@pytest.mark.postgres
@pytest.mark.skipif(not os.environ.get("LLM_EVAL_TEST_POSTGRES_URL"), reason="no Postgres")
def test_label_storage_postgres():
    repo = Repository(os.environ["LLM_EVAL_TEST_POSTGRES_URL"])
    repo.create_schema()
    check_label_storage(repo)


# ------------------------------------------------------------------- end to end


async def test_labels_grade_a_new_judge_without_relabelling(repo, fake_anthropic):
    """Label a run once, change the judge, and see from the same labels that it got better."""

    def suite(rubric: str) -> Suite:
        return Suite.model_validate(
            {
                "name": "qa",
                "dataset": {
                    "cases": [{"id": f"c{i}", "vars": {"q": str(i)}, "expected": str(i % 2)}
                              for i in range(6)]
                },
                "prompts": [{"id": "p", "template": "{{q}}"}],
                "models": [{"id": "m", "provider": "mock", "mode": "static", "text": "1"}],
                "scorers": [{"type": "llm_judge", "name": "judge", "rubric": rubric}],
            }
        )  # fmt: skip

    def handler(body, _request):
        prompt = body["messages"][0]["content"]
        correct = "<reference>\n1\n" in prompt
        score = 5 if correct or "lenient" in prompt else 1
        return httpx2.Response(
            200, json=message_json(json.dumps({"reasoning": "", "score": score}))
        )

    fake = fake_anthropic(handler)
    before = await execute(suite("Be lenient."), repo=repo, client_factory=fake.client)
    repo.save_labels(human(r, r.expected == "1", suite="qa") for r in before.results)
    labels = {x.key: x for x in repo.labels("qa", "judge")}
    assert calibrate(before, "judge", labels).kappa == 0  # passes everything

    after = await execute(suite("Must equal the reference."), repo=repo, client_factory=fake.client)
    assert after.suite_hash != before.suite_hash
    cal = calibrate(repo.get_run(after.id), "judge", labels)
    assert (cal.n_labels, cal.kappa) == (6, 1.0)

    repo.delete_run(before.id)
    assert len(repo.labels("qa")) == 6  # labels outlive the run they were made on


@pytest.fixture
def client(repo):
    settings = Settings(database_url="sqlite://", suites_dir=EXAMPLES)
    with TestClient(create_app(settings, repo=repo)) as c:
        yield c


def test_api_review_label_calibrate_and_undo(client, repo):
    results = [judged("a", 5), judged("b", 5), judged("b", 4, repeat=1), judged("c", 1)]
    repo.save_report(make_report("r1", results))
    queue = client.get("/api/runs/r1/review", params={"scorer": "judge"}).json()
    assert (queue["total"], queue["labelled"], len(queue["items"])) == (3, 0, 3)
    # blind: nothing in the payload gives away what the scorer said
    assert set(queue["items"][0]) == {
        "key", "case_id", "rendered_prompt", "expected", "output", "n_results",
    }  # fmt: skip
    assert {i["case_id"]: i["n_results"] for i in queue["items"]} == {"a": 1, "b": 2, "c": 1}

    for item in queue["items"]:
        body = {"scorer": "judge", "key": item["key"], "passed": item["case_id"] == "a"}
        res = client.put("/api/runs/r1/labels", json=body)
        assert res.status_code == 200
        assert res.json()["suite"] == "s"
    done = client.get("/api/runs/r1/review", params={"scorer": "judge"}).json()
    assert (done["labelled"], done["items"]) == (3, [])

    (cal,) = client.get("/api/runs/r1/calibration").json()
    assert cal["confusion"] == {"true_pass": 1, "false_pass": 2, "false_fail": 0, "true_fail": 1}
    assert {d["case_id"] for d in cal["disagreements"]} == {"b"}

    target = {"scorer": "judge", "key": answer_key(results[0])}
    assert client.delete("/api/runs/r1/labels", params=target).status_code == 204
    assert client.delete("/api/runs/r1/labels", params=target).status_code == 404
    again = client.get("/api/runs/r1/review", params={"scorer": "judge", "limit": 1}).json()
    assert [i["case_id"] for i in again["items"]] == ["a"]


def test_api_rejects_unknown_answers_and_scorers(client, repo):
    repo.save_report(make_report("r1", [judged("a", 5)]))
    good = {"scorer": "judge", "key": answer_key(judged("a", 5)), "passed": True}
    assert client.put("/api/runs/r1/labels", json=good | {"key": "0" * 64}).status_code == 404
    assert client.put("/api/runs/r1/labels", json=good | {"key": "zz"}).status_code == 422
    assert client.put("/api/runs/r1/labels", json=good | {"scorer": "nope"}).status_code == 404
    assert client.put("/api/runs/nope/labels", json=good).status_code == 404
    assert client.get("/api/runs/r1/review", params={"scorer": "nope"}).status_code == 404
    assert client.get("/api/runs/nope/calibration").status_code == 404
    assert repo.labels("s") == []


cli = CliRunner()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_EVAL_DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    monkeypatch.setenv("COLUMNS", "200")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def invoke(*args: str):
    return cli.invoke(app, list(args), catch_exceptions=False)


@pytest.fixture
def exported(env: Path) -> str:
    out = env / "run.json"
    suite = str(EXAMPLES / "support-answers.yaml")
    assert invoke("run", suite, "--baseline", "none", "-o", str(out)).exit_code == 0
    return str(out)


def test_cli_example_gate_from_files_only(exported: str, env: Path):
    """The committed example labels: `key_fact` is trustworthy, `similarity` is not."""
    base = ("calibrate", exported, "--labels", str(LABELS), "--min-kappa", "0.6")
    good = invoke(*base, "-s", "key_fact")
    assert good.exit_code == 0, good.output
    assert "24 of 24 answers labelled" in good.output
    assert "kappa 0.73" in good.output
    bad = invoke(*base)
    assert bad.exit_code == 1
    assert "similarity: kappa 0.50 is below 0.60" in bad.output
    assert "best" in bad.output
    assert "key_fact passed it, human says fail" in bad.output
    assert "| key_fact | 24/24 | 0.73 (substantial) |" in (env / "summary.md").read_text()
    few = invoke(*base, "-s", "key_fact", "--min-labels", "50")
    assert few.exit_code == 1
    assert "only 24 labelled answers (need 50)" in few.output


def test_cli_import_calibrate_export(exported: str, env: Path):
    run_id = json.loads(Path(exported).read_text())["id"]
    none = invoke("calibrate", run_id)
    assert none.exit_code == 2
    assert "no human labels yet" in none.output
    assert "imported 48 label(s)" in invoke("labels", "import", str(LABELS)).output
    res = invoke("calibrate", run_id, "--json", "-s", "similarity")
    (cal,) = json.loads(res.output)
    assert cal["suggested_cutoff"]["kappa"] > cal["kappa"]
    out = env / "labels.jsonl"
    assert invoke("labels", "export", "support-answers", "-o", str(out)).exit_code == 0
    assert out.read_text() == LABELS.read_text()


def test_cli_errors(exported: str, env: Path):
    missing = str(env / "nope.jsonl")
    assert invoke("calibrate", exported, "--labels", missing).exit_code == 2
    assert invoke("labels", "import", missing).exit_code == 2
    assert invoke("labels", "export", "nope", "-o", str(env / "x")).exit_code == 2
    unknown = invoke("calibrate", exported, "--labels", str(LABELS), "-s", "nope")
    assert unknown.exit_code == 2
    assert "no scorer 'nope'" in unknown.output
