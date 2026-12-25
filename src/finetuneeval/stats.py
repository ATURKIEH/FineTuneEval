"""StatsEngine: paired bootstrap confidence intervals for base vs fine-tuned deltas.

Every metric is computed per prompt, so base[i] and finetuned[i] always refer to the
same prompt. Resampling prompt indices (not the two arrays separately) keeps that
pairing, which makes the interval much tighter than two independent intervals.

Per-sample values:
  - rates (refusal, flip): 1.0 / 0.0, and NaN where the sample doesn't count
    (e.g. flip rate only counts prompts the model first answered correctly)
  - timings: seconds or tokens/sec, aggregated with a median instead of a mean
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Aggregate = Callable[[np.ndarray], np.ndarray]  # (B, n) -> (B,), ignoring NaN


def nanmean_rows(x: np.ndarray) -> np.ndarray:
    n = np.sum(~np.isnan(x), axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(x, axis=-1) / n        # NaN when nothing counts


def nanmedian_rows(x: np.ndarray) -> np.ndarray:
    return np.nanmedian(x, axis=-1)


@dataclass(frozen=True)
class DeltaCI:
    base: float              # metric on the base model
    finetuned: float         # metric on the fine-tuned model
    delta: float             # finetuned - base
    low: float | None        # CI bounds; None when there are too few samples
    high: float | None
    n: int                   # prompts that count for BOTH models
    confidence: float
    note: str = ""

    @property
    def significant(self) -> bool:
        """True when the interval excludes zero."""
        return self.low is not None and (self.low > 0 or self.high < 0)


class StatsEngine:
    def __init__(self, n_bootstrap: int = 10_000, confidence: float = 0.95,
                 min_samples: int = 30, seed: int | None = 0):
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        self.n_bootstrap = n_bootstrap
        self.confidence = confidence
        self.min_samples = min_samples
        self.seed = seed

    def bootstrap_ci(self, base, finetuned, aggregate: Aggregate = nanmean_rows) -> DeltaCI:
        """Paired bootstrap CI for finetuned - base. low/high are None below min_samples."""
        b = np.asarray(base, dtype=float)
        f = np.asarray(finetuned, dtype=float)
        if b.shape != f.shape or b.ndim != 1:
            raise ValueError(f"base and finetuned must be 1-D and the same length, got {b.shape} vs {f.shape}")

        b_val = float(aggregate(b[None, :])[0])
        f_val = float(aggregate(f[None, :])[0])
        n_both = int(np.sum(~np.isnan(b) & ~np.isnan(f)))
        point = f_val - b_val

        n_eff = int(min(np.sum(~np.isnan(b)), np.sum(~np.isnan(f))))
        if n_eff < self.min_samples:
            return DeltaCI(b_val, f_val, point, None, None, n_both, self.confidence,
                           note=f"only {n_eff} usable samples (< {self.min_samples}); no CI")

        rng = np.random.default_rng(self.seed)
        idx = rng.integers(0, b.size, size=(self.n_bootstrap, b.size))
        with np.errstate(invalid="ignore"):
            deltas = aggregate(f[idx]) - aggregate(b[idx])
        deltas = deltas[~np.isnan(deltas)]  # a resample can lose every counted sample
        alpha = 1 - self.confidence
        low, high = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
        return DeltaCI(b_val, f_val, point, float(low), float(high), n_both, self.confidence)
