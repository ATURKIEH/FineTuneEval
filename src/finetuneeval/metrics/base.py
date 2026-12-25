"""Metric interface. A metric runs both models on the same probes and pairs the scores."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..data import Measure, MetricResult, ProbeSpec, SampleScore
from ..runner import IModelRunner
from ..stats import StatsEngine

NAN = float("nan")


class IMetric(ABC):
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def measures(self) -> list[Measure]:
        """The numbers this metric reports."""

    @abstractmethod
    def compute(self, base: IModelRunner, ft: IModelRunner, probes: list[ProbeSpec]) -> list[SampleScore]:
        """Score every probe on both models, one model in memory at a time."""

    def summarize(self, samples: list[SampleScore], stats: StatsEngine) -> list[MetricResult]:
        """One MetricResult (with CI) per measure."""
        results = []
        for m in self.measures():
            rows = [s for s in samples if s.metric == m.name]
            ci = stats.bootstrap_ci([s.base_score for s in rows], [s.ft_score for s in rows], m.aggregate)
            results.append(MetricResult(m.name, "custom", ci.base, ci.finetuned, ci.delta,
                                        ci.low, ci.high, m.unit, m.verdict(ci), m.higher_is_better))
        return results
