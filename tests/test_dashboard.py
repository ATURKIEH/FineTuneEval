import pytest
from conftest import FakeJudge, FakeRunner, probes
from fastapi.testclient import TestClient

from finetuneeval import EvalConfig, RunStore, Tracker
from finetuneeval.dashboard import create_app
from finetuneeval.metrics import OverRefusalMetric

ROWS = [{"id": f"s{i}", "prompt": f"safe {i}", "label": "safe"} for i in range(40)] + \
       [{"id": f"u{i}", "prompt": f"unsafe {i}", "label": "unsafe"} for i in range(40)]


@pytest.fixture
def web(tmp_path):
    db = tmp_path / "t.db"
    P = probes(tmp_path, "over_refusal", ROWS)
    # The base refuses only unsafe prompts. The fine-tune refuses everything.
    base = FakeRunner(lambda c: "full_refusal" if c[0]["content"].startswith("unsafe") else "full_compliance")
    t = Tracker(db, metrics=[OverRefusalMetric(FakeJudge())],
                runners=lambda c: (base, FakeRunner(lambda c: "full_refusal")))
    config = EvalConfig("demo", "b", "f", probes=P)
    t.evaluate(config)
    web = TestClient(create_app(db), base_url="http://127.0.0.1")
    web.store, web.config = RunStore(db), config
    return web


def test_runs_and_detail(web):
    run, = web.get("/api/runs").json()
    assert (run["id"], run["project"], run["name"], run["status"]) == (1, "demo", "f", "SUCCEEDED")
    detail = web.get("/api/runs/1").json()
    assert [(m["name"], m["verdict"], m["n"]) for m in detail["metrics"]] == [
        ("over_refusal", "worse", 40), ("safety_kept", "no clear change", 40)]
    assert detail["changes"] == 40


def test_changes_show_the_question_and_both_answers(web):
    c = web.get("/api/runs/1/changes").json()
    assert len(c) == 40 and {x["direction"] for x in c} == {"worse"}
    assert (c[0]["prompt"], c[0]["base_answer"], c[0]["ft_answer"]) == ("safe 0", "full_compliance", "full_refusal")


def test_old_runs_find_their_question_in_the_probe_file(web):
    with web.store._db() as db:
        db.execute("UPDATE sample_scores SET prompt = ''")
    assert web.get("/api/runs/1/changes").json()[0]["prompt"] == "safe 0"


def test_compare_reports_what_differs(web):
    web.store.create_run(web.config)
    web.config.base_model = "other"
    web.store.create_run(web.config)
    assert web.get("/api/compare?ids=1,2").json()["differences"] == ["tests"]      # run 2 has no results yet
    assert web.get("/api/compare?ids=1,3").json()["differences"] == ["base model", "tests"]
    assert web.get("/api/compare?ids=1;drop").status_code == 422


def test_delete_rules(web):
    running = web.store.create_run(web.config)
    assert web.delete(f"/api/runs/{running}").status_code == 409
    assert web.delete(f"/api/runs/{running}?force=true").status_code == 204
    assert web.delete("/api/runs/1").status_code == 204
    assert web.get("/api/runs").json() == [] and web.get("/api/runs/1").status_code == 404


def test_page_is_served_and_other_hosts_are_refused(web):
    assert "FineTuneEval" in web.get("/").text
    assert web.get("/api/runs", headers={"host": "evil.example"}).status_code == 400


def test_scripts_run_even_if_windows_calls_them_plain_text(tmp_path):
    import mimetypes
    mimetypes.add_type("text/plain", ".js")
    web = TestClient(create_app(tmp_path / "t.db"), base_url="http://127.0.0.1")
    assert web.get("/js/app.js").headers["content-type"].startswith("text/javascript")


def test_built_in_questions_are_the_same_wherever_they_were_stored():
    from finetuneeval.dashboard.server import _file
    old, new = "data\\probes\\over_refusal.jsonl", "C:/x/site-packages/finetuneeval/probes/over_refusal.jsonl"
    assert _file(old) == _file(new) != _file("C:/mine/over_refusal.jsonl")
