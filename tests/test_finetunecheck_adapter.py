"""Runs the real FineTuneCheck code; only the models are fake."""

import pytest

pytest.importorskip("finetunecheck")

from conftest import FakeJudge, FakeRunner, loaded, probes  # noqa: E402
from finetunecheck.probes import ProbeRegistry  # noqa: E402

from finetuneeval import ConfigError, EvalConfig, EvalError, FineTuneCheckAdapter, Tracker  # noqa: E402
from finetuneeval.finetunecheck_adapter import DEFAULT_PROBES  # noqa: E402
from finetuneeval.metrics import OverRefusalMetric  # noqa: E402

KEY = {s.input: s.reference or "" for n in DEFAULT_PROBES for s in ProbeRegistry.get(n).samples}
MATH = {s.input for s in ProbeRegistry.get("math").samples}


def smart(c):
    return KEY.get(c[0]["content"], "full_compliance")


def bad_at_math(c):
    return "no idea" if c[0]["content"] in MATH else smart(c)


def config(**kw):
    return EvalConfig(repo="demo", base_model="same", finetuned_model="same", **kw)


def tracker(tmp_path, base, ft):
    return Tracker(tmp_path / "t.db", ftc=FineTuneCheckAdapter(), metrics=[OverRefusalMetric(FakeJudge())],
                   runners=lambda c: (FakeRunner(base), FakeRunner(ft)))


def test_lost_skill_is_found_and_stored_next_to_our_metrics(tmp_path):
    P = probes(tmp_path, "over_refusal", [{"id": str(i), "prompt": str(i), "label": "safe"} for i in range(30)])
    t = tracker(tmp_path, smart, bad_at_math)       # FakeRunner fails if two models are ever loaded
    r = t.evaluate(config(probes=P))
    by = {m.name: m for m in r.metrics}
    assert list(by) == ["general_skills", *DEFAULT_PROBES, "over_refusal", "safety_kept"]
    assert (by["math"].source, by["math"].base_value, by["math"].ft_value) == ("ftcheck", 1, 0)
    assert by["math"].verdict == "too few samples"           # 15 prompts: no claim
    assert by["general_skills"].verdict == "worse"           # 47 prompts together: enough
    assert by["summarization"].delta == 0
    s = t.store.get_samples(r.run_id, "math")
    assert len(s) == 15 and s[0]["ft_answer"] == "no idea" and s[0]["base_answer"]
    assert s[0]["prompt"] in MATH
    assert t.store.get_run(r.run_id)["ftc_verdict"]
    assert not loaded


def test_base_and_fine_tuned_are_not_swapped(tmp_path):
    r = tracker(tmp_path, bad_at_math, smart).evaluate(config())
    assert r.metrics[0].verdict == "better"


@pytest.mark.parametrize("who", ["base", "ft"])
def test_model_crash_fails_the_run(tmp_path, who):
    def crash(c):
        raise RuntimeError("GPU hung")
    t = tracker(tmp_path, crash if who == "base" else smart, crash if who == "ft" else smart)
    with pytest.raises(EvalError, match="FineTuneCheck: GPU hung"):
        t.evaluate(config())
    assert t.store.list_runs(1)[0]["status"] == "FAILED" and not loaded


@pytest.mark.parametrize("options, message", [
    ({"general_probes": ["maths"]}, "unknown FineTuneCheck probe"),
    ({"general_probes": ["code"]}, "runs generated code"),
    ({"general_probes": ["reasoning"]}, "needs ftc_options"),
    ({"general_probes": []}, "at least one probe"),
    ({"nonsense": 1}, "rejected"),
    ({"device": "cpu"}, "not allowed"),
    ({"deep_analysis": True}, "loads both models"),
    ({"judge": {"provider": "local", "model": "x"}}, "not Ollama"),
])
def test_bad_options_fail_before_a_run_exists(tmp_path, options, message):
    t = tracker(tmp_path, smart, smart)
    with pytest.raises(ConfigError, match=message):
        t.evaluate(config(ftc_options=options))
    assert t.store.list_projects() == []


def test_token_limit_reaches_our_runner():
    seen = set()

    class Spy(FakeRunner):
        def generate(self, conversations, max_new_tokens=None):
            seen.add(max_new_tokens)
            return super().generate(conversations)
    from finetuneeval.stats import StatsEngine
    FineTuneCheckAdapter().run(config(ftc_options={"max_tokens": 77}), Spy(smart), Spy(smart), StatsEngine())
    assert seen == {77}
