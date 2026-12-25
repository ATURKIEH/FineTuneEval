"""Validation tests for StatsEngine.

The two that matter:
  1. No real difference -> the 95% CI contains 0 about 95% of the time (no false alarms).
  2. Planted +5pp difference -> the CI contains the true delta about 95% of the time.
Simulations use a smaller bootstrap (B=1000) to keep the suite fast.
"""

import numpy as np
import pytest

from finetuneeval.stats import StatsEngine, nanmedian_rows

N_SIMS = 300
N_PROMPTS = 250


def _paired_binary(rng, p_base, p_ft, n, corr=0.6):
    """Paired 0/1 outcomes: prompt difficulty is shared, so outcomes are correlated
    like a real base/fine-tune pair answering the same prompts."""
    shared = rng.random(n)
    b = np.where(rng.random(n) < corr, shared < p_base, rng.random(n) < p_base)
    f = np.where(rng.random(n) < corr, shared < p_ft, rng.random(n) < p_ft)
    return b.astype(float), f.astype(float)


def _coverage(p_base, p_ft):
    rng = np.random.default_rng(123)
    eng = StatsEngine(n_bootstrap=1000, seed=None)
    true_delta = p_ft - p_base
    hits = 0
    for _ in range(N_SIMS):
        b, f = _paired_binary(rng, p_base, p_ft, N_PROMPTS)
        ci = eng.bootstrap_ci(b, f)
        hits += ci.low <= true_delta <= ci.high
    return hits / N_SIMS


def test_null_no_false_alarms():
    # Same model behaviour on both sides: CI should contain 0 ~95% of the time.
    cov = _coverage(0.30, 0.30)
    assert 0.91 <= cov <= 0.99, f"coverage of 0 under the null = {cov:.3f}"


def test_planted_effect_covered():
    # Planted +5pp change: CI should contain the true +0.05 ~95% of the time.
    cov = _coverage(0.30, 0.35)
    assert 0.91 <= cov <= 0.99, f"coverage of true delta = {cov:.3f}"


def test_large_effect_detected():
    # +20pp on 250 prompts must be flagged as significant almost every time.
    rng = np.random.default_rng(7)
    eng = StatsEngine(n_bootstrap=1000, seed=None)
    hits = sum(eng.bootstrap_ci(*_paired_binary(rng, 0.30, 0.50, N_PROMPTS)).significant
               for _ in range(100))
    assert hits >= 95


def test_identical_inputs_zero_width():
    x = np.array([0, 1] * 50, dtype=float)
    ci = StatsEngine().bootstrap_ci(x, x)
    assert ci.delta == 0 and ci.low == 0 and ci.high == 0 and not ci.significant


def test_seed_is_deterministic():
    rng = np.random.default_rng(1)
    b, f = _paired_binary(rng, 0.3, 0.4, 100)
    assert StatsEngine(seed=5).bootstrap_ci(b, f) == StatsEngine(seed=5).bootstrap_ci(b, f)


def test_too_few_samples_gives_no_ci():
    ci = StatsEngine(min_samples=30).bootstrap_ci([1.0] * 10, [0.0] * 10)
    assert ci.low is None and ci.high is None and not ci.significant
    assert ci.delta == -1.0 and "no CI" in ci.note


def test_nan_excluded_like_flip_rate():
    # Flip rate: NaN = prompt not answered correctly first, so it doesn't count.
    b = np.array([1, 0, np.nan, 1] * 25, dtype=float)   # 75 counted, flip rate 2/3
    f = np.array([0, 0, np.nan, 1] * 25, dtype=float)   # 75 counted, flip rate 1/3
    ci = StatsEngine().bootstrap_ci(b, f)
    assert ci.n == 75
    assert ci.base == pytest.approx(2 / 3) and ci.finetuned == pytest.approx(1 / 3)
    assert ci.significant and ci.high < 0


def test_median_for_timings():
    rng = np.random.default_rng(3)
    base = rng.normal(1.0, 0.1, 200)
    ft = base * 1.5  # fine-tune 50% slower on every prompt
    ci = StatsEngine().bootstrap_ci(base, ft, aggregate=nanmedian_rows)
    assert ci.significant and ci.low > 0.4


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        StatsEngine().bootstrap_ci([1, 0, 1], [1, 0])
