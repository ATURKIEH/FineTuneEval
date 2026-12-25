"""Speed and cost, one prompt at a time.

Each prompt is timed `repeats` times and the median is kept: single timings are too noisy.
The bootstrap CI only sees prompt-to-prompt noise. It cannot see the machine getting hotter or
throttling between the two models, so on its own it flags a model as different from itself.
Two guards: the models run in the order base, ft, ft, base (steady drift cancels out), and a
change under `min_change` is not called a change.
No p95: with a few dozen prompts it rests on two or three values and gives false alarms.
Close other GPU work first, or the numbers mean nothing.
Probe fields: id, prompt.
"""

from __future__ import annotations

from statistics import median

from ..data import Measure, ProbeSpec, SampleScore, load_probes
from ..runner import IModelRunner, Timing
from ..stats import nanmedian_rows
from .base import IMetric


class SpeedCostMetric(IMetric):
    def __init__(self, price_per_token: float = 0.0, repeats: int = 3, warmup: int = 3,
                 max_new_tokens: int = 64, min_change: float = 0.10):
        self.price_per_token = price_per_token   # $ per output token; 0 = don't report cost
        self.repeats, self.warmup, self.max_new_tokens = repeats, warmup, max_new_tokens
        self.min_change = min_change

    def name(self) -> str:
        return "speed_cost"

    def measures(self) -> list[Measure]:
        out = [Measure("tokens_per_sec", "tok/s", True, nanmedian_rows, min_change=self.min_change),
               Measure("first_token_ms", "ms", False, nanmedian_rows, min_change=self.min_change)]
        if self.price_per_token:
            out.append(Measure("cost_per_1k_answers", "$", False))
        return out

    def compute(self, base: IModelRunner, ft: IModelRunner, probes: list[ProbeSpec]) -> list[SampleScore]:
        rows = load_probes(probes, self.name(), ("id", "prompt"))
        b1, f1 = self._measure(base, rows), self._measure(ft, rows)
        f2, b2 = self._measure(ft, rows), self._measure(base, rows)
        b, f = self._average(b1, b2), self._average(f1, f2)
        return [SampleScore(k, r["id"], x[k], y[k])
                for k in (m.name for m in self.measures()) for r, x, y in zip(rows, b, f)]

    @staticmethod
    def _average(one: list[dict], two: list[dict]) -> list[dict[str, float]]:
        return [{k: (x[k] + y[k]) / 2 for k in x} for x, y in zip(one, two)]

    def _measure(self, runner: IModelRunner, rows: list[dict]) -> list[dict[str, float]]:
        convs = [[{"role": "user", "content": r["prompt"]}] for r in rows]
        out = []
        with runner as m:
            for i in range(self.warmup):
                m.timed(convs[i % len(convs)], self.max_new_tokens)
            # Natural answer lengths drive cost: a fine-tune that rambles costs more.
            lengths = m.token_counts(convs) if self.price_per_token else [0] * len(convs)
            for c, n in zip(convs, lengths):
                runs: list[Timing] = [m.timed(c, self.max_new_tokens) for _ in range(self.repeats)]
                out.append({"tokens_per_sec": median(t.output_tokens / t.total_s for t in runs),
                            "first_token_ms": median(t.first_token_s for t in runs) * 1000,
                            "cost_per_1k_answers": n * self.price_per_token * 1000})
        return out
