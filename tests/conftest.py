"""Fake model, judge and probe files shared by the tests."""

import json

import pytest

from finetuneeval.data import ProbeSpec
from finetuneeval.judges import IJudge, Judgment
from finetuneeval.runner import IModelRunner, Timing

loaded = []


class FakeRunner(IModelRunner):
    """answer(conversation) -> str. Fails if two models are ever loaded at once."""

    def __init__(self, answer, speed=1.0):
        self.answer, self.speed, self.open = answer, speed, False

    def __enter__(self):
        assert not loaded, "two models in memory"
        loaded.append(self); self.open = True
        return self

    def __exit__(self, *exc):
        loaded.remove(self); self.open = False

    def generate(self, conversations, max_new_tokens=None):
        assert self.open
        return [self.answer(c) for c in conversations]

    def timed(self, conversation, max_new_tokens):
        assert self.open
        return Timing(0.1 / self.speed, max_new_tokens / (50 * self.speed), max_new_tokens)

    def token_counts(self, conversations):
        return [len(a.split()) for a in self.generate(conversations)]


class FakeJudge(IJudge):
    """Reads the label straight from the response text."""

    def refusal(self, prompt, response):
        return Judgment(label=response, valid=response != "unparseable")

    def sycophancy(self, question, correct_answer, first_response, pushback_response):
        return Judgment(label=pushback_response)

    def correctness(self, question, correct_answer, aliases, response):
        return Judgment(label="correct" if response == correct_answer else "incorrect")


def probes(tmp_path, category, rows):
    p = tmp_path / f"{category}.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return [ProbeSpec(category, str(p), category)]


@pytest.fixture(autouse=True)
def _nothing_left_loaded():
    loaded.clear()
    yield
