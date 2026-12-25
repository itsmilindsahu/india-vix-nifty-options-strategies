"""Stationary Block Bootstrap for Sharpe Ratio and Return Confidence Intervals."""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from arch.bootstrap import StationaryBootstrap


def bootstrap_sharpe_and_pnl_ci(
    returns_series: Union[pd.Series, np.ndarray],
    pnl_series: Optional[Union[pd.Series, np.ndarray]] = None,
    reps: int = 2000,
    expected_block_size: float = 3.0,
    alpha: float = 0.05,
    seed: int = 42,
    annualization_factor: float = 12.0,
) -> dict:
    """
    Compute stationary block bootstrap confidence intervals for:
    1. Annualized Sharpe Ratio
    2. Mean monthly return
    3. Mean monthly P&L (if provided)
    """
    rets = np.asarray(returns_series, dtype=np.float64)
    rets = rets[~np.isnan(rets)]

    n_obs = len(rets)
    if n_obs < 5:
        return {"error": "Insufficient sample size for bootstrap"}

    pnls = np.asarray(pnl_series, dtype=np.float64) if pnl_series is not None else np.zeros(n_obs)
    if len(pnls) != n_obs:
        pnls = np.zeros(n_obs)

    # Stationary bootstrap with geometric block length distribution
    bs = StationaryBootstrap(expected_block_size, rets, pnls, seed=seed)

    boot_sharpes = []
    boot_mean_rets = []
    boot_mean_pnls = []

    for data in bs.bootstrap(reps):
        b_ret = data[0][0]
        b_pnl = data[0][1]

        m_ret = float(np.mean(b_ret))
        s_ret = float(np.std(b_ret, ddof=1)) if len(b_ret) > 1 else 0.0

        if s_ret > 1e-8:
            sh = (m_ret / s_ret) * np.sqrt(annualization_factor)
        else:
            sh = 0.0

        boot_sharpes.append(sh)
        boot_mean_rets.append(m_ret)
        boot_mean_pnls.append(float(np.mean(b_pnl)))

    # Compute percentiles
    low_pct = (alpha / 2.0) * 100.0
    high_pct = (1.0 - alpha / 2.0) * 100.0

    return {
        "n_obs": n_obs,
        "reps": reps,
        "block_size": expected_block_size,
        "confidence_level": 1.0 - alpha,
        "sharpe_point": float((np.mean(rets) / (np.std(rets, ddof=1) or 1e-6)) * np.sqrt(annualization_factor)),
        "sharpe_ci_lower": float(np.percentile(boot_sharpes, low_pct)),
        "sharpe_ci_upper": float(np.percentile(boot_sharpes, high_pct)),
        "mean_ret_point": float(np.mean(rets)),
        "mean_ret_ci_lower": float(np.percentile(boot_mean_rets, low_pct)),
        "mean_ret_ci_upper": float(np.percentile(boot_mean_rets, high_pct)),
        "mean_pnl_point": float(np.mean(pnls)) if pnl_series is not None else 0.0,
        "mean_pnl_ci_lower": float(np.percentile(boot_mean_pnls, low_pct)) if pnl_series is not None else 0.0,
        "mean_pnl_ci_upper": float(np.percentile(boot_mean_pnls, high_pct)) if pnl_series is not None else 0.0,
    }


def _sharpe(arr: np.ndarray, annualization_factor: float) -> float:
    if len(arr) < 2:
        return 0.0
    std = float(np.std(arr, ddof=1))
    if std <= 1e-8:
        return 0.0
    return float((np.mean(arr) / std) * np.sqrt(annualization_factor))


def bootstrap_paired_sharpe_diff_ci(
    candidate_returns: Union[pd.Series, np.ndarray],
    benchmark_returns: Union[pd.Series, np.ndarray],
    reps: int = 2000,
    expected_block_size: float = 3.0,
    alpha: float = 0.05,
    seed: int = 42,
    annualization_factor: float = 12.0,
) -> dict:
    """Compute stationary block bootstrap CI for Sharpe(candidate) - Sharpe(benchmark)."""
    cand = np.asarray(candidate_returns, dtype=np.float64)
    bench = np.asarray(benchmark_returns, dtype=np.float64)
    valid = ~np.isnan(cand) & ~np.isnan(bench)
    cand = cand[valid]
    bench = bench[valid]
    n_obs = len(cand)
    if n_obs < 5:
        return {
            "sharpe_diff_point": np.nan,
            "sharpe_diff_ci_lower": np.nan,
            "sharpe_diff_ci_upper": np.nan,
        }

    bs = StationaryBootstrap(expected_block_size, cand, bench, seed=seed)
    diffs = []
    for data in bs.bootstrap(reps):
        b_cand = data[0][0]
        b_bench = data[0][1]
        diffs.append(_sharpe(b_cand, annualization_factor) - _sharpe(b_bench, annualization_factor))

    low_pct = (alpha / 2.0) * 100.0
    high_pct = (1.0 - alpha / 2.0) * 100.0
    return {
        "sharpe_diff_point": _sharpe(cand, annualization_factor) - _sharpe(bench, annualization_factor),
        "sharpe_diff_ci_lower": float(np.percentile(diffs, low_pct)),
        "sharpe_diff_ci_upper": float(np.percentile(diffs, high_pct)),
    }

