"""Data objects shared by the metrics and the tracker, plus the probe-file loader."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from .stats import Aggregate, DeltaCI, nanmean_rows


@dataclass(frozen=True)
class ProbeSpec:
    name: str
    path: str            # .csv or .jsonl
    category: str        # which metric uses it: over_refusal | sycophancy | speed_cost
    judge_type: str = ""


@dataclass(frozen=True)
class SampleScore:
    """One prompt, both models. NaN means the prompt does not count for this measure."""
    metric: str          # name of the Measure it belongs to
    probe_id: str
    base_score: float
    ft_score: float
    base_answer: str = ""      # what the judge read; empty for timing metrics
    ft_answer: str = ""


@dataclass(frozen=True)
class Measure:
    """One number a metric reports. A metric can report several from the same answers."""
    name: str
    unit: str
    higher_is_better: bool
    aggregate: Aggregate = nanmean_rows
    note: str = ""
    min_change: float = 0.0     # relative change below this is treated as machine noise

    def verdict(self, ci: DeltaCI) -> str:
        if ci.low is None:
            return "too few samples"
        if ci.low <= 0 <= ci.high or abs(ci.delta) < self.min_change * abs(ci.base):
            return "no clear change"
        return "better" if (ci.delta > 0) == self.higher_is_better else "worse"

    def result(self, ci: DeltaCI, source: str) -> "MetricResult":
        return MetricResult(self.name, source, ci.base, ci.finetuned, ci.delta, ci.low, ci.high,
                            self.unit, self.verdict(ci), self.higher_is_better, self.note)


@dataclass(frozen=True)
class MetricResult:
    name: str
    source: str          # "ftcheck" | "custom"
    base_value: float
    ft_value: float
    delta: float
    ci_low: float | None
    ci_high: float | None
    unit: str
    verdict: str = ""                       # better | worse | no clear change | too few samples
    higher_is_better: bool | None = None    # None when unknown (some FineTuneCheck numbers)
    note: str = ""                          # shown next to the verdict


class RunStatus(str, Enum):
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class RunResult:
    run_id: int
    status: RunStatus
    metrics: list[MetricResult] = field(default_factory=list)

    @property
    def regressions(self) -> list[MetricResult]:
        return [m for m in self.metrics if m.verdict == "worse"]


@dataclass(frozen=True)
class FtcReport:
    """What the FineTuneCheck adapter hands back."""
    verdict: str                    # FineTuneCheck's own overall verdict
    results: list[MetricResult]
    samples: list[SampleScore]


def load_probes(probes: list[ProbeSpec], category: str, required: tuple[str, ...]) -> list[dict]:
    """Rows of every probe file in `category`. Fails early on missing fields or duplicate ids."""
    rows: list[dict] = []
    for spec in (p for p in probes if p.category == category):
        path = Path(spec.path)
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as f:
                new = [json.loads(line) for line in f if line.strip()]
        elif path.suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as f:
                new = list(csv.DictReader(f))
        else:
            raise ValueError(f"{path}: probes must be .csv or .jsonl")
        for r in new:
            missing = [k for k in required if r.get(k) in (None, "")]
            if missing:
                raise ValueError(f"{path}: row {r.get('id')!r} is missing {missing}")
        rows += new
    if not rows:
        raise ValueError(f"no probes for category {category!r}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate probe ids in category {category!r}")
    return rows
