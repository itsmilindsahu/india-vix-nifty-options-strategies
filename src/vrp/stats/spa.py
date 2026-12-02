"""Hansen's Superior Predictive Ability (SPA) and White's Reality Check via arch package."""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from arch.bootstrap import SPA


def run_hansen_spa(
    benchmark_returns: Union[pd.Series, np.ndarray],
    candidate_returns_df: Union[pd.DataFrame, Dict[str, Union[pd.Series, np.ndarray]]],
    reps: int = 1000,
    block_size: int = 3,
    seed: int = 42,
) -> dict:
    """
    Execute Hansen (2005) Superior Predictive Ability (SPA) test and White's Reality Check.
    
    H0: The benchmark is not inferior to any of the candidate models.
    (i.e. no candidate model achieves statistically superior risk-adjusted return over benchmark)
    
    NOTE: SPA accepts LOSSES (lower is better), so we pass negative returns: loss = -return.
    """
    bench_arr = np.asarray(benchmark_returns, dtype=np.float64)

    if isinstance(candidate_returns_df, dict):
        cand_df = pd.DataFrame(candidate_returns_df)
    else:
        cand_df = candidate_returns_df.copy()

    # Align samples and remove NaNs
    valid_mask = ~np.isnan(bench_arr) & cand_df.notna().all(axis=1)
    bench_clean = bench_arr[valid_mask]
    cand_clean = cand_df[valid_mask].values

    if len(bench_clean) < 10 or cand_clean.shape[1] == 0:
        return {
            "error": "Insufficient valid observations or no candidate models.",
            "pvalue_consistent": np.nan,
            "pvalue_lower": np.nan,
            "pvalue_upper": np.nan,
        }

    # Losses = negative returns
    bench_loss = -bench_clean
    cand_loss = -cand_clean

    int_block_size = max(1, int(round(block_size)))
    spa = SPA(
        benchmark=bench_loss,
        models=cand_loss,
        reps=int(reps),
        block_size=int_block_size,
        bootstrap="stationary",
        seed=seed,
    )
    spa.compute()

    p_vals = spa.pvalues
    return {
        "n_obs": int(len(bench_clean)),
        "n_candidates": int(cand_clean.shape[1]),
        "candidate_names": list(cand_df.columns),
        "reps": int(reps),
        "block_size": float(block_size),
        "pvalue_consistent": float(p_vals.get("consistent", np.nan)),
        "pvalue_lower": float(p_vals.get("lower", np.nan)),
        "pvalue_upper": float(p_vals.get("upper", np.nan)),
        "benchmark_inferior_at_5pct": bool(p_vals.get("consistent", 1.0) < 0.05),
    }
