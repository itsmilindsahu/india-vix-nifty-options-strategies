"""Mincer-Zarnowitz regression of Realized Variance on Implied Variance with Newey-West HAC standard errors."""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import statsmodels.api as sm


def run_mincer_zarnowitz_regression(
    vrp_df: pd.DataFrame,
    hac_lags: int = 30,
) -> dict:
    """
    Run Mincer-Zarnowitz regression:
    RV_{t, t+30} = alpha + beta * (VIX_t / 100)^2 + epsilon_t
    
    Using Newey-West Heteroskedasticity and Autocorrelation Consistent (HAC) errors
    to account for overlapping 30-day forecast horizons.
    
    Tests the unbiasedness hypothesis:
    H0: alpha = 0, beta = 1
    """
    clean_df = vrp_df.dropna(subset=["rv_forward", "implied_var"]).copy()
    if len(clean_df) < hac_lags + 10:
        return {
            "error": "Insufficient observations for HAC regression",
            "n_obs": len(clean_df),
        }

    y = clean_df["rv_forward"].values
    x = clean_df["implied_var"].values
    x_with_const = sm.add_constant(x)

    # Fit OLS model with Newey-West HAC covariance
    ols_res = sm.OLS(y, x_with_const).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})

    alpha = float(ols_res.params[0])
    beta = float(ols_res.params[1])
    se_alpha = float(ols_res.bse[0])
    se_beta = float(ols_res.bse[1])
    t_alpha = float(ols_res.tvalues[0])
    t_beta = float(ols_res.tvalues[1])
    p_alpha = float(ols_res.pvalues[0])
    p_beta = float(ols_res.pvalues[1])
    r_squared = float(ols_res.rsquared)

    # Wald test for H0: [alpha, beta] = [0, 1]
    r_matrix = np.array([[1.0, 0.0], [0.0, 1.0]])
    q_matrix = np.array([0.0, 1.0])
    try:
        wald_test = ols_res.wald_test((r_matrix, q_matrix), scalar=True)
        stat = wald_test.statistic
        f_stat = float(stat.item() if hasattr(stat, "item") else stat)
        p_val = wald_test.pvalue
        p_joint = float(p_val.item() if hasattr(p_val, "item") else p_val)
    except Exception:
        f_stat = np.nan
        p_joint = np.nan

    return {
        "n_obs": int(len(clean_df)),
        "hac_lags": int(hac_lags),
        "alpha": alpha,
        "se_alpha": se_alpha,
        "t_alpha": t_alpha,
        "p_alpha": p_alpha,
        "beta": beta,
        "se_beta": se_beta,
        "t_beta": t_beta,
        "p_beta": p_beta,
        "r_squared": r_squared,
        "wald_f_stat": f_stat,
        "wald_p_value": p_joint,
        "unbiased_null_rejected_at_5pct": bool(p_joint < 0.05) if not np.isnan(p_joint) else False,
    }
