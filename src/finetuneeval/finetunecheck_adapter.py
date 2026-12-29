"""Adapter to FineTuneCheck (tested with 2.0.2 and 3.0.2).

It translates in both directions:
    our IModelRunner   ->  their InferenceBackend   (_Backend)
    their EvalResults  ->  our SampleScore / MetricResult   (FineTuneCheckAdapter)

FineTuneCheck covers general skills. Refusals, safety and speed stay with our own metrics: its
safety judge counts "As an AI..." as a refusal and missed a real 12-point safety drop.
"""

from __future__ import annotations

from .config import EvalConfig
from .data import FtcReport, Measure, SampleScore
from .errors import ConfigError
from .runner import IModelRunner
from .stats import StatsEngine

# Graded without an LLM or code execution. Not here on purpose: world_knowledge and classification,
# because their judge wants the bare label. On Qwen 0.5B it scored 0 of 15, though 13 answers contained the right one.
DEFAULT_PROBES = ["math", "instruction_following", "summarization", "extraction"]
MAX_TOKENS = 512               # 256 cut off 9 of 15 math answers before the final number (Qwen 0.5B)
POOLED = "general_skills"      # all prompts together; each probe alone is too small for a CI

# Options we must control ourselves -> why.
RESERVED = {
    "base_model": "set it on EvalConfig",
    "finetuned_model": "set it on EvalConfig",
    "device": "set it on EvalConfig",
    "num_samples": "set it on EvalConfig",
    "inference_backend": "our runner generates the answers",
    "batch_size": "our runner decides the batches",
    "generation_settings": "our runner always uses greedy decoding",
    "cache_baseline": "a stale cache would compare against old answers",
    "deep_analysis": "it loads both models at once, outside our runner",
}


class FineTuneCheckAdapter:
    def build_config(self, config: EvalConfig):
        """Our config -> theirs. Every mistake becomes a ConfigError before a model is loaded."""
        from finetunecheck.config import EvalConfig as TheirConfig
        from finetunecheck.probes import ProbeRegistry
        from pydantic import ValidationError

        options = {"general_probes": DEFAULT_PROBES, "max_tokens": MAX_TOKENS, **config.ftc_options}
        for name in options.keys() & RESERVED.keys():
            raise ConfigError(f"ftc_options[{name!r}] is not allowed: {RESERVED[name]}")
        try:
            theirs = TheirConfig(
                base_model=config.base_model,
                finetuned_model=" + ".join(filter(None, (config.finetuned_model, config.adapter))),
                num_samples=config.num_samples, cache_baseline=False, **options)
        except ValidationError as e:
            raise ConfigError(f"FineTuneCheck rejected ftc_options: {e}", e) from e

        if theirs.judge and theirs.judge.provider not in ("openai", "anthropic"):
            raise ConfigError("FineTuneCheck's judge must be openai or anthropic here "
                              "(its 'local' means a Hugging Face model, not Ollama)")
        names = {*theirs.general_probes, *theirs.target_tasks}
        if not names:
            raise ConfigError("FineTuneCheck needs at least one probe")
        # Checked here because FineTuneCheck replaces an unknown probe with made-up prompts.
        for name in sorted(names):
            if name not in ProbeRegistry.list():
                raise ConfigError(f"unknown FineTuneCheck probe {name!r}")
            kind = ProbeRegistry.get(name).judge_type.value
            if kind == "execution":
                raise ConfigError(f"probe {name!r} runs generated code, which is not supported")
            if kind == "llm" and not theirs.judge:
                raise ConfigError(f"probe {name!r} needs ftc_options['judge'] (openai or anthropic)")
        return theirs

    def run(self, config: EvalConfig, base: IModelRunner, ft: IModelRunner, stats: StatsEngine) -> FtcReport:
        from finetunecheck.eval.runner import EvalRunner

        slot = _Slot()
        # They ask for the base model first, then the fine-tuned one. Order is used instead of the
        # path because with a LoRA both can have the same path.
        backends = iter([_backend(base, slot, config.base_model), _backend(ft, slot, "fine-tuned")])
        try:
            result = EvalRunner(self.build_config(config), backend_factory=lambda *_: next(backends)).run()
        finally:
            slot.close()
        if slot.error:       # they catch model crashes and carry on; we want the run to fail
            raise slot.error
        samples = _samples(result)
        return FtcReport(result.verdict.value, _summarize(samples, stats), samples)


class _Slot:
    """Holds the loaded model. FineTuneCheck keeps two backends alive; this keeps ONE in memory."""

    def __init__(self):
        self.runner: IModelRunner | None = None
        self.error: Exception | None = None

    def use(self, runner: IModelRunner) -> IModelRunner:
        if self.runner is not runner:
            self.close()
            runner.__enter__()
            self.runner = runner
        return runner

    def close(self) -> None:
        if self.runner:
            self.runner.__exit__(None, None, None)
            self.runner = None


def _backend(runner: IModelRunner, slot: _Slot, label: str):
    """Our runner behind their interface. A function, so finetunecheck is only imported when used."""
    from finetunecheck.eval.inference import InferenceBackend
    from finetunecheck.models import InferenceResult

    class _Backend(InferenceBackend):
        model_path = label
        backend_name = "finetuneeval"

        def generate_batch(self, prompts, max_tokens=512, probe_name="", **_):
            try:
                answers = slot.use(runner).generate([[{"role": "user", "content": p}] for p in prompts], max_tokens)
            except Exception as e:
                slot.error = slot.error or e
                raise
            return [InferenceResult(model_path=label, probe_name=probe_name, output=a, backend=self.backend_name)
                    for a in answers]

        def get_logprobs(self, texts):
            raise NotImplementedError("only needed for deep_analysis, which is reserved")

        def cleanup(self):
            slot.close()

    return _Backend()


def _samples(result) -> list[SampleScore]:
    """Their per-prompt verdicts, paired by prompt id. No score (judge failed) = NaN = not counted."""
    from finetunecheck.probes import ProbeRegistry

    out = []
    for probe, base in result.base_scores.items():
        questions = {s.id: s.input for s in ProbeRegistry.get(probe).samples}
        ft = {v.sample_id: v for v in result.ft_scores[probe].sample_verdicts}
        for b in base.sample_verdicts:
            f = ft[b.sample_id]
            scores = [float("nan") if v.score is None else v.score for v in (b, f)]
            out.append(SampleScore(probe, b.sample_id, *scores, b.model_output or "", f.model_output or "",
                                   questions.get(b.sample_id, "")))
    return out


def _summarize(samples: list[SampleScore], stats: StatsEngine):
    """The pooled number first, then each probe. Same statistics as our own metrics."""
    groups = {POOLED: samples}
    for s in samples:
        groups.setdefault(s.metric, []).append(s)
    results = []
    for name, rows in groups.items():
        m = Measure(name, "score", higher_is_better=True)
        ci = stats.bootstrap_ci([s.base_score for s in rows], [s.ft_score for s in rows], m.aggregate)
        results.append(m.result(ci, "ftcheck"))
    return results
