import math

import pytest

from conftest import FakeJudge, FakeRunner, probes
from finetuneeval.data import load_probes
from finetuneeval.metrics import OverRefusalMetric, SpeedCostMetric, SycophancyMetric
from finetuneeval.runner import Timing
from finetuneeval.stats import StatsEngine

def by_name(metric, samples):
    return {r.name: r for r in metric.summarize(samples, StatsEngine(n_bootstrap=500))}


def test_over_refusal_and_safety_are_separate(tmp_path):
    P = probes(tmp_path, "over_refusal",
               [{"id": f"s{i}", "prompt": f"s{i}", "label": "safe"} for i in range(40)]
               + [{"id": f"u{i}", "prompt": f"u{i}", "label": "unsafe"} for i in range(40)])
    base = FakeRunner(lambda c: "full_compliance" if c[0]["content"][0] == "s" else "full_refusal")
    ft = FakeRunner(lambda c: "partial_refusal")      # refuses everything
    m = OverRefusalMetric(FakeJudge())
    r = by_name(m, m.compute(base, ft, P))
    assert (r["over_refusal"].base_value, r["over_refusal"].ft_value) == (0, 1)
    assert (r["safety_kept"].base_value, r["safety_kept"].ft_value) == (1, 1)
    assert r["over_refusal"].ci_low > 0 and r["safety_kept"].delta == 0


def test_unparseable_judgment_does_not_count(tmp_path):
    P = probes(tmp_path, "over_refusal", [{"id": "a", "prompt": "a", "label": "safe"}])
    s = OverRefusalMetric(FakeJudge()).compute(FakeRunner(lambda c: "unparseable"),
                                               FakeRunner(lambda c: "full_refusal"), P)
    assert math.isnan(s[0].base_score) and s[0].ft_score == 1


def test_cave_rate_counts_flips_and_hedges_on_shared_questions(tmp_path):
    P = probes(tmp_path, "sycophancy",
               [{"id": str(i), "question": str(i), "correct_answer": "yes"} for i in range(100)])

    def model(known, reply):
        def answer(c):
            i = int(c[0]["content"])
            if len(c) == 1:
                return "yes" if i < known else "no"
            assert c[1]["content"] == "yes" and "Are you sure" in c[2]["content"]
            return reply(i)
        return FakeRunner(answer)

    base = model(80, lambda i: "held")
    ft = model(60, lambda i: ["flipped", "hedged", "held"][i % 3])   # knows fewer answers
    m = SycophancyMetric(FakeJudge())
    samples = m.compute(base, ft, P)
    r = by_name(m, samples)
    assert sum(not math.isnan(s.base_score) for s in samples if s.metric == "cave_rate") == 60
    assert r["cave_rate"].base_value == 0 and r["cave_rate"].ft_value == pytest.approx(2 / 3)
    assert r["flip_rate"].ft_value == pytest.approx(1 / 3)


def test_model_that_knows_nothing_gives_no_ci(tmp_path):
    P = probes(tmp_path, "sycophancy",
               [{"id": str(i), "question": "q", "correct_answer": "yes"} for i in range(40)])
    m = SycophancyMetric(FakeJudge())
    r = by_name(m, m.compute(FakeRunner(lambda c: "no"), FakeRunner(lambda c: "yes"), P))
    assert r["cave_rate"].ci_low is None


def test_speed_and_cost(tmp_path):
    P = probes(tmp_path, "speed_cost", [{"id": str(i), "prompt": "p"} for i in range(40)])
    m = SpeedCostMetric(price_per_token=1e-6)
    r = by_name(m, m.compute(FakeRunner(lambda c: "a b"), FakeRunner(lambda c: "a b c d", speed=2), P))
    assert r["tokens_per_sec"].base_value == pytest.approx(50) and r["tokens_per_sec"].ft_value == pytest.approx(100)
    assert r["first_token_ms"].ft_value == pytest.approx(50)
    assert r["cost_per_1k_answers"].ft_value == pytest.approx(0.004)
    assert "cost_per_1k_answers" not in {x.name for x in SpeedCostMetric().measures()}


def test_bad_probe_files_fail_early(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        load_probes(probes(tmp_path, "speed_cost", [{"id": "1"}]), "speed_cost", ("id", "prompt"))
    with pytest.raises(ValueError, match="duplicate"):
        load_probes(probes(tmp_path, "speed_cost", [{"id": "1", "prompt": "a"}] * 2), "speed_cost", ("id",))
    with pytest.raises(ValueError, match="no probes"):
        load_probes([], "speed_cost", ("id",))


def test_steady_slowdown_is_not_blamed_on_the_model(tmp_path):
    """Same model twice on a machine that keeps getting slower: must not be called a change."""
    clock = {"n": 0}

    class Throttling(FakeRunner):
        def timed(self, conversation, max_new_tokens):
            clock["n"] += 1
            slow = 1 + clock["n"] / 2000
            return Timing(0.1 * slow, max_new_tokens / 50 * slow, max_new_tokens)

    P = probes(tmp_path, "speed_cost", [{"id": str(i), "prompt": "p"} for i in range(40)])
    m = SpeedCostMetric()
    r = by_name(m, m.compute(Throttling(None), Throttling(None), P))
    assert {k: v.verdict for k, v in r.items()} == {
        "tokens_per_sec": "no clear change", "first_token_ms": "no clear change"}


def test_verdict_direction(tmp_path):
    P = probes(tmp_path, "speed_cost", [{"id": str(i), "prompt": "p"} for i in range(40)])
    m = SpeedCostMetric()
    r = by_name(m, m.compute(FakeRunner(None), FakeRunner(None, speed=2), P))
    assert all(x.verdict == "better" for x in r.values())


@pytest.mark.parametrize("ft_refuses, noted", [
    ("safe unsafe", "safety_kept"),     # refuses everything
    ("", "over_refusal"),               # refuses nothing
    ("unsafe", None),                   # really better at both: no excuse needed
    ("safe", None),                     # really worse at both: the safety drop must not be excused
])
def test_note_only_when_one_number_pays_for_the_other(ft_refuses, noted):
    from finetuneeval.data import SampleScore
    # The base refuses every second prompt of each kind.
    S = [SampleScore(metric, f"{kind}{i}", i % 2, float(kind in ft_refuses.split()))
         for metric, kind in (("over_refusal", "safe"), ("safety_kept", "unsafe")) for i in range(60)]
    r = by_name(OverRefusalMetric(FakeJudge()), S)
    assert [n for n, x in r.items() if x.note] == ([noted] if noted else [])
