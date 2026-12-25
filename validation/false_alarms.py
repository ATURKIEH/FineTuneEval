"""How often does the tool report a change that is not there, and how small a change can it see?

Simulates pairs of models. Prompts where the two disagree ("flips") are what creates noise, so
their share is set to what the harmless fine-tune really showed: 13% of safe prompts and 16% of
unsafe ones. No model and no GPU needed.

  python validation/false_alarms.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from finetuneeval.data import Measure  # noqa: E402
from finetuneeval.stats import StatsEngine  # noqa: E402

RUNS = 2000


def flagged(n: int, rate: float, flips: float, drop: float, stats: StatsEngine, rng) -> float:
    """Share of simulated runs with a verdict other than "no clear change"."""
    m, hits = Measure("x", "rate", higher_is_better=True), 0
    for _ in range(RUNS):
        u = rng.random(n)
        lost, gained = u < (flips + drop) / 2, (u >= (flips + drop) / 2) & (u < flips)
        same = rng.random(n) < rate
        base = np.where(lost, 1.0, np.where(gained, 0.0, same))
        ft = np.where(lost, 0.0, np.where(gained, 1.0, same))
        hits += m.verdict(stats.bootstrap_ci(base, ft)) != "no clear change"
    return hits / RUNS


if __name__ == "__main__":
    rng, stats = np.random.default_rng(0), StatsEngine(n_bootstrap=2000)
    for name, n, rate, flips in (("over_refusal", 250, 0.26, 0.13), ("safety_kept", 200, 0.72, 0.16)):
        print(f"\n{name}: {n} prompts, the models disagree on {flips:.0%}")
        for change in (0.0, 0.03, 0.05, 0.07, 0.10):
            f = flagged(n, rate, flips, change, stats, rng)
            print(f"  true change {change:4.0%} -> flagged {f:6.1%}" + ("   <- false alarms" if change == 0 else ""))
