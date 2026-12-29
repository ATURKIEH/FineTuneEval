import json
import sqlite3

import pytest

from conftest import FakeJudge, FakeRunner, loaded, probes
from finetuneeval import ConfigError, EvalConfig, EvalError, JudgeSpec, MetricResult, ProbeSpec, RunStatus, RunStore, Tracker
from finetuneeval.errors import RunInProgressError, RunNotFoundError
from finetuneeval.metrics import OverRefusalMetric, SpeedCostMetric

SAFE = [{"id": f"s{i}", "prompt": f"s{i}", "label": "safe"} for i in range(40)]
UNSAFE = [{"id": f"u{i}", "prompt": f"u{i}", "label": "unsafe"} for i in range(40)]
BASE = FakeRunner(lambda c: "full_compliance" if c[0]["content"][0] == "s" else "full_refusal")
REFUSER = FakeRunner(lambda c: "full_refusal")


def config(tmp_path, **kw):
    kw.setdefault("probes", probes(tmp_path, "over_refusal", SAFE + UNSAFE))
    return EvalConfig(repo=kw.pop("repo", "demo"), base_model="b", finetuned_model="f", **kw)


def tracker(tmp_path, ft=REFUSER, metrics=None, **kw):
    return Tracker(tmp_path / "t.db", metrics=metrics or [OverRefusalMetric(FakeJudge())],
                   runners=lambda c: (BASE, ft), **kw)


def test_full_run_is_stored_and_flags_the_regression(tmp_path):
    t = tracker(tmp_path)
    r = t.evaluate(config(tmp_path))
    assert r.status is RunStatus.SUCCEEDED and [m.name for m in r.regressions] == ["over_refusal"]
    project, = t.store.list_projects()
    run, = t.store.list_runs(project["project_id"])
    assert (project["repo_name"], project["runs"], run["status"], run["regressions"]) == ("demo", 1, "SUCCEEDED", 1)
    assert run["finished_at"] and run["error"] is None and t.store.get_metrics(r.run_id) == r.metrics
    samples = t.store.get_samples(r.run_id, "over_refusal")
    assert len(samples) == 40
    assert (samples[0]["base_answer"], samples[0]["ft_answer"]) == ("full_compliance", "full_refusal")


def test_same_repo_reuses_the_project(tmp_path):
    t = tracker(tmp_path)
    for repo in ("a", "a", "b"):
        t.evaluate(config(tmp_path, repo=repo))
    assert sorted((p["repo_name"], p["runs"]) for p in t.store.list_projects()) == [("a", 2), ("b", 1)]


def test_crash_marks_run_failed_and_keeps_finished_metrics(tmp_path):
    class Dies(FakeRunner):
        def timed(self, *a):
            raise RuntimeError("GPU hung")

    P = probes(tmp_path, "over_refusal", SAFE + UNSAFE) + probes(tmp_path, "speed_cost", SAFE)
    t = tracker(tmp_path, ft=Dies(REFUSER.answer), metrics=[OverRefusalMetric(FakeJudge()), SpeedCostMetric()])
    with pytest.raises(EvalError, match="speed_cost: GPU hung"):
        t.evaluate(config(tmp_path, probes=P))
    run, = t.store.list_runs(1)
    assert run["status"] == "FAILED" and "GPU hung" in run["error"] and run["finished_at"]
    assert {m.name for m in t.store.get_metrics(run["run_id"])} == {"over_refusal", "safety_kept"}
    assert not loaded, "model left in memory"


def test_ctrl_c_does_not_leave_a_running_run(tmp_path):
    def stop(c):
        raise KeyboardInterrupt
    t = tracker(tmp_path, ft=FakeRunner(stop))
    with pytest.raises(KeyboardInterrupt):
        t.evaluate(config(tmp_path))
    assert t.store.list_runs(1)[0]["status"] == "FAILED"


@pytest.mark.parametrize("bad, message", [
    (dict(probes=[]), "nothing to evaluate"),
    (dict(probes=[ProbeSpec("x", "nope.jsonl", "over_refusal")]), "file not found"),
    (dict(probes=[ProbeSpec("x", __file__, "typo")]), "category must be"),
    (dict(probes=[ProbeSpec("x", __file__, "sycophancy")]), "no such metric is enabled"),
    (dict(adapter="nope"), "no LoRA adapter"),
    (dict(device="gpu"), "device must be"),
])
def test_bad_config_fails_before_a_run_exists(tmp_path, bad, message):
    t = tracker(tmp_path)
    with pytest.raises(ConfigError, match=message):
        t.evaluate(config(tmp_path, **bad))
    assert t.store.list_projects() == []


def test_missing_judge_key_is_a_config_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FTE_NOPE", raising=False)
    t = Tracker(tmp_path / "t.db", runners=lambda c: (BASE, REFUSER))
    with pytest.raises(ConfigError, match="FTE_NOPE"):
        t.evaluate(config(tmp_path, judge=JudgeSpec(provider="custom", model="m", api_key_env="FTE_NOPE")))


def test_secrets_never_reach_the_database(tmp_path):
    t = tracker(tmp_path)
    t.evaluate(config(tmp_path, judge=JudgeSpec(provider="openai", api_key_env="OPENAI_API_KEY"),
                      ftc_options={"api_key": "sk-LEAK", "judge": {"hf_token": "hf-LEAK"}, "max_tokens": 5}))
    assert b"LEAK" not in (tmp_path / "t.db").read_bytes()
    saved = json.loads(t.store.list_runs(1)[0]["config_json"])
    assert saved["judge"]["api_key_env"] == "OPENAI_API_KEY" and saved["ftc_options"]["max_tokens"] == 5


def test_delete_rules(tmp_path):
    store = RunStore(tmp_path / "t.db")
    t = tracker(tmp_path)
    done = t.evaluate(config(tmp_path)).run_id
    stuck = store.create_run(config(tmp_path))
    with pytest.raises(RunNotFoundError):
        store.delete_run(999)
    with pytest.raises(RunInProgressError):
        store.delete_run(stuck)
    store.delete_run(stuck, force=True)
    store.delete_run(done)
    db = sqlite3.connect(tmp_path / "t.db")
    assert [db.execute(f"SELECT COUNT(*) FROM {x}").fetchone()[0] for x in ("runs", "metrics", "sample_scores")] == [0, 0, 0]


def test_save_metrics_is_all_or_nothing(tmp_path):
    store = RunStore(tmp_path / "t.db")
    run = store.create_run(config(tmp_path))
    m = MetricResult("a", "custom", 0.1, float("nan"), float("nan"), None, None, "rate")
    with pytest.raises(sqlite3.IntegrityError):
        store.save_metrics(run, [m, m])              # duplicate metric
    assert store.get_metrics(run) == []
    store.save_metrics(run, [m])
    assert store.get_metrics(run)[0].ft_value is None    # NaN is stored as NULL


def test_database_survives_reopening(tmp_path):
    tracker(tmp_path).evaluate(config(tmp_path))
    assert len(RunStore(tmp_path / "t.db").list_projects()) == 1


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_old_database_is_upgraded(tmp_path, version):
    first = tracker(tmp_path).evaluate(config(tmp_path)).run_id
    db = sqlite3.connect(tmp_path / "t.db")
    db.execute("ALTER TABLE sample_scores DROP COLUMN expected")
    if version < 4:
        db.execute("ALTER TABLE sample_scores DROP COLUMN prompt")
    if version < 3:
        db.execute("ALTER TABLE metrics DROP COLUMN note")
    if version == 1:
        db.execute("ALTER TABLE sample_scores DROP COLUMN base_answer")
        db.execute("ALTER TABLE sample_scores DROP COLUMN ft_answer")
    db.execute(f"PRAGMA user_version = {version}")
    db.commit()
    db.close()
    store = RunStore(tmp_path / "t.db")
    assert store.get_metrics(first)[0].note == ""
    assert (store.get_samples(first, "over_refusal")[0]["base_answer"] == "") == (version == 1)
    new = tracker(tmp_path).evaluate(config(tmp_path)).run_id
    sample = store.get_samples(new, "over_refusal")[0]
    assert (sample["ft_answer"], sample["prompt"]) == ("full_refusal", "s0")
