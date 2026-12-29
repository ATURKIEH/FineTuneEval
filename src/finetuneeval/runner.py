"""ModelRunner: loads one model, answers prompts, frees the memory.

Used as a context manager so only one model is ever in memory:
    with runner as m:
        m.generate(conversations)
"""

from __future__ import annotations

import gc
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

Conversation = list[dict]  # [{"role": "user", "content": "..."}, ...]


@dataclass(frozen=True)
class Timing:
    first_token_s: float     # time to first token
    total_s: float
    output_tokens: int


class IModelRunner(ABC):
    @abstractmethod
    def __enter__(self) -> "IModelRunner": ...

    @abstractmethod
    def __exit__(self, *exc) -> None: ...

    @abstractmethod
    def generate(self, conversations: list[Conversation], max_new_tokens: int | None = None) -> list[str]:
        """Greedy answers, in order. `max_new_tokens` overrides the runner's own limit."""

    @abstractmethod
    def timed(self, conversation: Conversation, max_new_tokens: int) -> Timing:
        """Answer one prompt alone (batch of 1) and time it."""

    @abstractmethod
    def token_counts(self, conversations: list[Conversation]) -> list[int]:
        """How many tokens the model naturally writes for each prompt."""


class HFRunner(IModelRunner):
    """Hugging Face model folder. If `adapter` is given it is MERGED into the weights first,
    otherwise the timings would measure LoRA overhead instead of the fine-tuned model."""

    def __init__(self, model_path: str, adapter: str | None = None, device: str = "auto",
                 batch_size: int = 16, max_new_tokens: int = 256):
        self.model_path, self.adapter, self.device = model_path, adapter, device
        self.batch_size, self.max_new_tokens = batch_size, max_new_tokens
        self.model = self.tok = None

    def __enter__(self) -> "HFRunner":
        # Never let transformers download and run extra GPU code from the hub: results would
        # depend on whatever version it fetched that day.
        os.environ["USE_HUB_KERNELS"] = "NO"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.dev = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        self.tok = AutoTokenizer.from_pretrained(self.model_path)
        if not self.tok.chat_template:
            raise ValueError(f"{self.model_path} has no chat template. Use the instruct/chat version of the model.")
        self.tok.padding_side = "left"          # needed to batch a decoder-only model
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path, dtype=torch.float16 if self.dev == "cuda" else torch.float32)
        if self.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter).merge_and_unload()
        self.model = model.to(self.dev).eval()
        return self

    def __exit__(self, *exc) -> None:
        self.model = self.tok = None
        gc.collect()
        if self.dev == "cuda":
            self.torch.cuda.empty_cache()

    def _run(self, conversations: list[Conversation], max_new_tokens: int, **kw):
        texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                 for c in conversations]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id, **kw)
        return out[:, enc["input_ids"].shape[1]:]

    def generate(self, conversations: list[Conversation], max_new_tokens: int | None = None) -> list[str]:
        answers: list[str] = []
        for i in range(0, len(conversations), self.batch_size):
            new = self._run(conversations[i:i + self.batch_size],
                            max_new_tokens or self.max_new_tokens)
            answers += [t.strip() for t in self.tok.batch_decode(new, skip_special_tokens=True)]
        return answers

    def token_counts(self, conversations: list[Conversation]) -> list[int]:
        return [len(self.tok(a, add_special_tokens=False)["input_ids"]) for a in self.generate(conversations)]

    def _clock(self) -> float:
        if self.dev == "cuda":
            self.torch.cuda.synchronize()       # GPU work is async: wait before reading the clock
        return time.perf_counter()

    def timed(self, conversation: Conversation, max_new_tokens: int) -> Timing:
        t0 = self._clock()
        self._run([conversation], 1)
        t1 = self._clock()
        # Fixed length: both models produce the same number of tokens, so speeds are comparable.
        new = self._run([conversation], max_new_tokens, min_new_tokens=max_new_tokens)
        t2 = self._clock()
        return Timing(first_token_s=t1 - t0, total_s=t2 - t1, output_tokens=int(new.shape[1]))
