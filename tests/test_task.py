"""The user's own test set: loading, grading, the CLI option and the dashboard."""

import json

import pytest
from conftest import FakeJudge, FakeRunner, probes
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from finetuneeval import ConfigError, EvalConfig, ProbeSpec, Tracker, cli, tracker
from finetuneeval.dashboard import create_app
from finetuneeval.judges import RuleJudge
from finetuneeval.metrics import TaskMetric

ROWS = [{"prompt": f"ticket {i}", "answer": "billing"} for i in range(40)]
BASE, TUNED = (lambda c: "Send it to sales."), (lambda c: "This one goes to Billing.")


def task(judge=None):
    return TaskMetric(judge or RuleJudge(whole_answer=True))


@pytest.mark.parametrize("answer, response, label", [
    ("billing", "Let me think. It is about money. Billing!", "correct"),     # not only the first sentence
    ("billing", "sales", "incorrect"),
    ("bill", "billing", "incorrect"),                                        # whole words only
    ("5", "The result is 3.5", "incorrect"), ("5", "So x = 5.", "correct"),
    ("5", "x = -5", "incorrect"), ("1000", "It costs $1,000.", "correct"),
    ("A", "A", "correct"), ("A", "It is a sales question, so B.", "incorrect"), ("B", "The answer is B) support", "correct"),
    ("billing", "Not billing, sales.", "incorrect"), ("billing", "It isn't billing.", "incorrect"),
    ("الفواتير", "قسم الفواتير", "correct"), ("<=", "use <= here", "correct"),
])
def test_rule_grading(answer, response, label):
    assert RuleJudge(whole_answer=True).correctness("q", answer, [], response).label == label


def test_several_accepted_answers_and_no_judge_call_for_an_exact_match(tmp_path):
    P = probes(tmp_path, "task_score", [{"id": "a", "prompt": "q", "answer": ["USA", "United States"]}])

    class Never(FakeJudge):
        def correctness(self, *a):
            raise AssertionError("should not be asked")
    s, = task(Never()).compute(FakeRunner(lambda c: "united states."), FakeRunner(lambda c: "USA"), P)
    assert (s.base_score, s.ft_score, s.expected) == (1, 1, "USA / United States")


def test_csv_and_missing_ids(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("prompt,answer\n2+2?,4\n3+3?,6\n", encoding="utf-8-sig")
    s = task().compute(FakeRunner(lambda c: "4"), FakeRunner(lambda c: "6"), [ProbeSpec("t", str(f), "task_score")])
    assert [(x.probe_id, x.base_score, x.ft_score) for x in s] == [("00001", 1, 0), ("00002", 0, 1)]


@pytest.mark.parametrize("text, message", [
    ('{"prompt": "a"}', "row 1 is missing answer"), ('{"prompt": "a", "answer": "b"}\n{oops', "line 2 is not valid JSON"),
    ('["a"]', "line 1 must look like"), ("", "no probes"),
])
def test_bad_test_set_is_caught_before_a_run_exists(tmp_path, text, message):
    f = tmp_path / "t.jsonl"
    f.write_text(text, encoding="utf-8")
    t = Tracker(tmp_path / "t.db")
    with pytest.raises(ConfigError, match=message):
        t.evaluate(EvalConfig("demo", "b", "f", probes=[ProbeSpec("t", str(f), "task_score")]))
    assert t.store.list_projects() == []


def test_cli_to_dashboard(tmp_path, monkeypatch):
    monkeypatch.setattr(tracker.Tracker.__init__, "__defaults__", (
        *tracker.Tracker.__init__.__defaults__[:-1], lambda c: (FakeRunner(BASE), FakeRunner(TUNED))))
    f = tmp_path / "mine.jsonl"

    def run(rows):
        f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        return CliRunner().invoke(cli.app, ["run", "--base", "b", "--ft", "f", "--test-set", str(f), "--metrics", "",
                                            "--no-skills", "--judge", "rule", "--db", str(tmp_path / "t.db")])
    r = run(ROWS)
    assert r.exit_code == 0 and "40 questions" in r.output and "better" in r.output, r.output
    web = TestClient(create_app(tmp_path / "t.db"), base_url="http://127.0.0.1")
    c = web.get("/api/runs/1/changes").json()
    assert len(c) == 40 and (c[0]["direction"], c[0]["expected"]) == ("better", "billing")
    run(ROWS)
    assert web.get("/api/compare?ids=1,2").json()["differences"] == []
    assert "no verdict" in run(ROWS[:5]).output
    assert web.get("/api/compare?ids=1,3").json()["differences"] == ["questions"]      # same file, edited


def test_the_llm_judge_never_grades_the_users_test(tmp_path):
    """Only code compares with the answer key, also when an LLM judge is set for refusals."""
    from finetuneeval import JudgeSpec
    from finetuneeval.tracker import _default_metrics
    task_metric, refusal, _ = _default_metrics(EvalConfig("r", "b", "f", judge=JudgeSpec()))
    assert task_metric.judge.name == "rule" and refusal.judge.name.startswith("local:")
