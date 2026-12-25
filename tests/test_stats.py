"""Tests for statistical significance: PSR, DSR, Hansen SPA, and Bootstrap CI."""

import pytest
import numpy as np
import pandas as pd

from vrp.experiments.new_filters import _statistical_tests
from vrp.stats.bootstrap import (
    bootstrap_paired_sharpe_diff_ci,
    bootstrap_sharpe_and_pnl_ci,
)
from vrp.stats.deflated_sharpe import (
    EvaluationCounter,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
)
from vrp.stats.spa import run_hansen_spa


def test_probabilistic_and_deflated_sharpe():
    # Reset counter
    EvaluationCounter.reset()
    assert EvaluationCounter.get_count() == 1

    # Simulate 10 trials
    for i in range(10):
        EvaluationCounter.record_evaluation(sharpe=1.0 + i * 0.1)

    assert EvaluationCounter.get_count() == 10

    # PSR of observed Sharpe 1.5 against 0.0 benchmark
    psr = probabilistic_sharpe_ratio(observed_sr=1.5, benchmark_sr=0.0, n_samples=60)
    assert psr > 0.95

    # DSR accounting for 10 trials should be strictly lower than PSR against 0.0
    dsr, exp_max_sr = deflated_sharpe_ratio(observed_sr=1.5, n_samples=60)
    assert exp_max_sr > 0.0
    assert dsr < psr


def test_hansen_spa():
    np.random.seed(42)
    # Benchmark returns: average 0.5% per month
    bench = np.random.normal(0.005, 0.04, 60)
    # Superior candidate model: average 2.0% per month
    good_cand = np.random.normal(0.020, 0.04, 60)
    # Inferior candidate model: average -0.5% per month
    bad_cand = np.random.normal(-0.005, 0.04, 60)

    res = run_hansen_spa(
        benchmark_returns=bench,
        candidate_returns_df={"good": good_cand, "bad": bad_cand},
        reps=200,
        block_size=3,
    )

    assert "pvalue_consistent" in res
    assert not np.isnan(res["pvalue_consistent"])
    assert res["n_candidates"] == 2


def test_stationary_bootstrap_ci():
    np.random.seed(42)
    rets = np.random.normal(0.015, 0.03, 50)
    pnls = rets * 100000.0

    res = bootstrap_sharpe_and_pnl_ci(rets, pnls, reps=300, expected_block_size=3.0)

    assert "sharpe_ci_lower" in res
    assert "sharpe_ci_upper" in res
    assert res["sharpe_ci_lower"] < res["sharpe_ci_upper"]
    assert res["mean_ret_ci_lower"] < res["mean_ret_ci_upper"]


def test_paired_sharpe_diff_ci_and_statistical_tests():
    rng = np.random.default_rng(7)
    n = 24
    cycles = [f"2025-{i + 1:02d}" for i in range(n)]
    bench_pnl = rng.normal(5000.0, 40000.0, n)
    cand_pnl = bench_pnl + rng.normal(15000.0, 10000.0, n)

    res = bootstrap_paired_sharpe_diff_ci(cand_pnl / 5_000_000.0, bench_pnl / 5_000_000.0, reps=200)
    assert res["sharpe_diff_ci_lower"] < res["sharpe_diff_ci_upper"]
    assert res["sharpe_diff_ci_lower"] <= res["sharpe_diff_point"] <= res["sharpe_diff_ci_upper"]

    base = pd.DataFrame({"cycle_id": cycles, "net_pnl": bench_pnl})
    cand = pd.DataFrame({"cycle_id": cycles, "net_pnl": cand_pnl})
    other = pd.DataFrame({"cycle_id": cycles, "net_pnl": bench_pnl - 2000.0})
    stats_df = _statistical_tests(
        {"Core 1: original filtered": other, "VIX-Nifty divergence": cand},
        base,
        base,
        bootstrap_reps=200,
    )
    assert len(stats_df) == 2
    assert "paired_block_bootstrap_sharpe_diff_ci_low" in stats_df.columns
    assert "paired_block_bootstrap_sharpe_diff_ci_high" in stats_df.columns
    assert "holm_adjusted_p_value" in stats_df.columns
