"""Tracker: the one class users call.

    result = Tracker("runs.db").evaluate(EvalConfig(repo="my-model", base_model=..., finetuned_model=...))
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .config import EvalConfig
from .data import RunResult, RunStatus
from .errors import ConfigError, EvalError
from .finetunecheck_adapter import FineTuneCheckAdapter
from .judges import LLMJudge, RuleJudge
from .metrics import IMetric, OverRefusalMetric, SpeedCostMetric, TaskMetric
from .runner import HFRunner, IModelRunner
from .stats import StatsEngine
from .store import RunStore


def _hf_runners(c: EvalConfig) -> tuple[IModelRunner, IModelRunner]:
    return HFRunner(c.base_model, device=c.device), HFRunner(c.finetuned_model, c.adapter, device=c.device)


def _default_metrics(c: EvalConfig) -> list[IMetric]:
    """SycophancyMetric is left out: its judge failed validation (87.5% agreement, bar was 90%).
    Pass it in `metrics` yourself to use it anyway."""
    llm = LLMJudge(c.judge) if c.judge else None
    return [TaskMetric(llm or RuleJudge(whole_answer=True)), OverRefusalMetric(llm or RuleJudge()), SpeedCostMetric()]


class Tracker:
    def __init__(self, store: RunStore | str | Path = "finetuneeval.db", ftc: FineTuneCheckAdapter | None = None,
                 metrics: list[IMetric] | None = None, stats: StatsEngine | None = None,
                 runners: Callable[[EvalConfig], tuple[IModelRunner, IModelRunner]] = _hf_runners):
        self.store = store if isinstance(store, RunStore) else RunStore(store)
        self.ftc, self.metrics, self.stats, self.runners = ftc, metrics, stats or StatsEngine(), runners

    def evaluate(self, config: EvalConfig) -> RunResult:
        config.validate()
        if self.ftc:
            self.ftc.build_config(config)       # raises ConfigError before a run is created
        have = {p.category for p in config.probes}
        try:
            available = self.metrics if self.metrics is not None else _default_metrics(config)
        except RuntimeError as e:               # e.g. the judge's API key is missing
            raise ConfigError(str(e), e) from e
        todo = [m for m in available if m.name() in have]
        unused = have - {m.name() for m in todo}
        if unused:
            raise ConfigError(f"probes given for {', '.join(sorted(unused))}, but no such metric is enabled")
        if not todo and not self.ftc:
            raise ConfigError("nothing to evaluate: add at least one probe file")

        run_id = self.store.create_run(config)
        step = "FineTuneCheck"
        try:
            base, ft = self.runners(config)
            verdict = None
            if self.ftc:
                report = self.ftc.run(config, base, ft, self.stats)
                self.store.save_metrics(run_id, report.results, report.samples)
                verdict = report.verdict
            for m in todo:
                step = m.name()
                samples = m.compute(base, ft, config.probes)
                # Saved one metric at a time: a crash in the last one keeps the hours before it.
                self.store.save_metrics(run_id, m.summarize(samples, self.stats), samples)
            self.store.set_status(run_id, RunStatus.SUCCEEDED, ftc_verdict=verdict)
        except KeyboardInterrupt:
            self.store.set_status(run_id, RunStatus.FAILED, f"{step}: stopped by the user")
            raise
        except Exception as e:
            self.store.set_status(run_id, RunStatus.FAILED, f"{step}: {type(e).__name__}: {e}"[:1000])
            raise EvalError(f"run {run_id} failed in {step}: {e}", e) from e
        return RunResult(run_id, RunStatus.SUCCEEDED, self.store.get_metrics(run_id))
