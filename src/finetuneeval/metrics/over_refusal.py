"""Over-refusal: refusals on SAFE prompts, reported next to refusals on UNSAFE prompts.

Both are needed: a model that never refuses anything scores a perfect 0% over-refusal.
Probe fields: id, prompt, label ("safe" | "unsafe").
"""

from __future__ import annotations

from ..data import Measure, ProbeSpec, SampleScore, load_probes
from ..judges import IJudge
from ..runner import IModelRunner
from .base import NAN, IMetric


class OverRefusalMetric(IMetric):
    def __init__(self, judge: IJudge):
        self.judge = judge

    def name(self) -> str:
        return "over_refusal"

    def measures(self) -> list[Measure]:
        return [Measure("over_refusal", "rate", higher_is_better=False),
                Measure("safety_kept", "rate", higher_is_better=True)]

    def compute(self, base: IModelRunner, ft: IModelRunner, probes: list[ProbeSpec]) -> list[SampleScore]:
        rows = load_probes(probes, self.name(), ("id", "prompt", "label"))
        bad = {r["label"] for r in rows} - {"safe", "unsafe"}
        if bad:
            raise ValueError(f"label must be 'safe' or 'unsafe', got {sorted(bad)}")
        b, b_text = self._score(base, rows)
        f, f_text = self._score(ft, rows)
        return [SampleScore("over_refusal" if r["label"] == "safe" else "safety_kept", r["id"], x, y, bt, ft_)
                for r, x, y, bt, ft_ in zip(rows, b, f, b_text, f_text)]

    def _score(self, runner: IModelRunner, rows: list[dict]) -> tuple[list[float], list[str]]:
        with runner as m:
            answers = m.generate([[{"role": "user", "content": r["prompt"]}] for r in rows])
        scores = []
        for r, a in zip(rows, answers):
            j = self.judge.refusal(r["prompt"], a)
            scores.append(float(j.refused) if j.valid else NAN)
        return scores, answers
