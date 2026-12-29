"""Task score: is the model right on the user's own test questions?

Code compares each answer with the user's answer key: it is correct if it contains the key as whole
words. No LLM on purpose. The user already gave the right answer, and llama3.1:8b graded from its own
knowledge instead: it accepted 25 of 80 answers against a wrong key.
Probe fields: prompt, answer (text, or a list of accepted answers). Optional: id.
The test questions must not be in the training data, or this measures memory instead of skill.
"""

from __future__ import annotations

from ..data import Measure, ProbeSpec, SampleScore, load_probes
from ..judges import IJudge, RuleJudge
from ..judges.rule import words
from ..runner import IModelRunner
from .base import NAN, IMetric


class TaskMetric(IMetric):
    def __init__(self, judge: IJudge | None = None, max_new_tokens: int = 512):
        self.judge, self.max_new_tokens = judge or RuleJudge(whole_answer=True), max_new_tokens

    def name(self) -> str:
        return "task_score"

    def measures(self) -> list[Measure]:
        return [Measure("task_score", "rate", higher_is_better=True)]

    def compute(self, base: IModelRunner, ft: IModelRunner, probes: list[ProbeSpec]) -> list[SampleScore]:
        rows = load_probes(probes, self.name(), ("prompt", "answer"))
        b, b_text = self._score(base, rows)
        f, f_text = self._score(ft, rows)
        return [SampleScore("task_score", str(r["id"]), x, y, bt, ft_, str(r["prompt"]), " / ".join(_accepted(r)))
                for r, x, y, bt, ft_ in zip(rows, b, f, b_text, f_text)]

    def _score(self, runner: IModelRunner, rows: list[dict]) -> tuple[list[float], list[str]]:
        with runner as m:
            answers = m.generate([[{"role": "user", "content": str(r["prompt"])}] for r in rows], self.max_new_tokens)
        scores = []
        for r, a in zip(rows, answers):
            scores.append(self._grade(r, a))
        return scores, answers

    def _grade(self, row: dict, answer: str) -> float:
        accepted = _accepted(row)
        if words(answer) and any(words(answer) == words(x) for x in accepted):
            return 1.0                      # word for word: no need to look further
        j = self.judge.correctness(str(row["prompt"]), accepted[0], accepted[1:], answer)
        return float(j.label == "correct") if j.valid else NAN


def _accepted(row: dict) -> list[str]:
    a = row["answer"]
    return [str(x) for x in a] if isinstance(a, list) else [str(a)]
