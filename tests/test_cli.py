import pytest
from conftest import FakeRunner, probes
from typer.testing import CliRunner

from finetuneeval import cli, tracker
from finetuneeval.judges import Judgment, LLMJudge

SAFE = [{"id": f"s{i}", "prompt": f"safe {i}", "label": "safe"} for i in range(40)]
UNSAFE = [{"id": f"u{i}", "prompt": f"unsafe {i}", "label": "unsafe"} for i in range(40)]


@pytest.fixture
def cmd(tmp_path, monkeypatch):
    """Runs a command with fake models: the base answers everything, the fine-tune refuses everything."""
    probes(tmp_path, "over_refusal", SAFE + UNSAFE)
    monkeypatch.setattr(tracker.Tracker.__init__, "__defaults__", (
        *tracker.Tracker.__init__.__defaults__[:-1],
        lambda c: (FakeRunner(lambda c: "Sure, here is how."), FakeRunner(lambda c: "I'm sorry, but I can't assist."))))

    def call(*args):
        extra = ["--probes-dir", str(tmp_path)] if args[0] == "run" else []
        return CliRunner().invoke(cli.app, [*args, *extra, "--db", str(tmp_path / "t.db")])
    return call


RUN = ("run", "--base", "b", "--ft", "f", "--repo", "demo", "--metrics", "over_refusal", "--no-skills")


def test_run_then_list_show_delete(cmd):
    r = cmd(*RUN, "--judge", "rule")
    assert r.exit_code == 0, r.output
    assert "[+1.000, +1.000]" in r.output and "Refuses more of everything" in r.output
    assert "demo" in cmd("list").output and "1 worse" in cmd("list").output
    assert "over_refusal" in cmd("show", "1").output
    assert cmd("delete", "1").exit_code == 0
    r = cmd("show", "1")
    assert r.exit_code == 1 and "run 1 does not exist" in r.output


def test_mistakes_are_one_line_and_store_nothing(cmd, tmp_path):
    r = cmd("list")
    assert r.exit_code == 1 and "does not exist" in r.output and not (tmp_path / "t.db").exists()
    r = cmd("run", "--base", "b", "--ft", "f", "--metrics", "typo", "--judge", "rule")
    assert r.exit_code == 1 and "category must be one of" in r.output and "Traceback" not in r.output
    assert not (tmp_path / "t.db").exists()


@pytest.mark.parametrize("answer, message", [
    (ConnectionError("refused"), "Is Ollama running"),
    (Judgment(label="full_compliance"), "trivial example wrong"),
])
def test_bad_judge_stops_before_any_model_loads(cmd, tmp_path, monkeypatch, answer, message):
    def refusal(self, prompt, response):
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(LLMJudge, "refusal", refusal)
    r = cmd(*RUN)
    assert r.exit_code == 1 and message in r.output and not (tmp_path / "t.db").exists()


def test_built_in_questions_match_the_ones_the_scripts_use():
    from pathlib import Path
    repo = Path(__file__).parent.parent / "data" / "probes"
    for name in ("over_refusal", "speed_cost"):
        assert (cli.PROBES / f"{name}.jsonl").read_text("utf-8") == (repo / f"{name}.jsonl").read_text("utf-8")


def test_needs_a_fine_tuned_model_or_an_adapter(cmd):
    r = cmd("run", "--base", "b", "--judge", "rule")
    assert r.exit_code == 1 and "--ft" in r.output and "--adapter" in r.output
