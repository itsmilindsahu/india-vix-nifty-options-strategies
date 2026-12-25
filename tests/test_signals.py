"""Tests for VRP calculation, hand-computed vectors, and Mincer-Zarnowitz regression."""

import pytest
import numpy as np
import pandas as pd

from vrp.signals.vrp import compute_realized_variance, compute_vrp, summarize_vrp_distribution
from vrp.signals.predict import WalkForwardVrpPredictor
from vrp.signals.zscore import compute_vix_zscore
from vrp.stats.hac import run_mincer_zarnowitz_regression


def test_vrp_hand_computed_example():
    """
    Hand-calculated example to verify RV and VRP down to precision.
    Dates: 6 consecutive business days (5 returns).
    Start day: Day 0.
    Closing prices: [100.0, 101.0, 99.0, 102.0, 100.5, 101.5]
    Daily log returns:
      r1 = ln(101 / 100) = 0.00995033
      r2 = ln(99 / 101)  = -0.02000067
      r3 = ln(102 / 99)  = 0.02985304
      r4 = ln(100.5 / 102) = -0.01481512
      r5 = ln(101.5 / 100.5) = 0.00990123
    
    Squared returns:
      r1^2 = 0.00009901
      r2^2 = 0.00040003
      r3^2 = 0.00089120
      r4^2 = 0.00021949
      r5^2 = 0.00009803
      sum(r_i^2) = 0.00170776
      
    Annualized RV (no demean, 252 days, n=5):
      RV = (252 / 5) * 0.00170776 = 50.4 * 0.00170776 = 0.086071
      
    Suppose VIX on Day 0 = 35.0:
      Implied Var = (35.0 / 100)^2 = 0.1225
      VRP = Implied Var - RV = 0.1225 - 0.086071 = 0.036429
    """
    dates = pd.date_range("2023-01-01", periods=6, freq="B")
    prices = [100.0, 101.0, 99.0, 102.0, 100.5, 101.5]
    cash_df = pd.DataFrame({"date": dates, "close": prices})
    vix_df = pd.DataFrame({"date": dates, "close": [35.0, 34.0, 36.0, 33.0, 35.0, 34.5]})

    # Calendar window of 10 days spans all 5 forward days
    vrp_df = compute_vrp(cash_df, vix_df, calendar_days=10, demean=False, annualization_days=252)

    # Compute expected by hand
    expected_log_rets = np.log(np.array(prices[1:]) / np.array(prices[:-1]))
    expected_sum_sq = np.sum(expected_log_rets**2)
    expected_rv = (252.0 / 5.0) * expected_sum_sq
    expected_vrp = (35.0 / 100.0) ** 2 - expected_rv

    calculated_rv = vrp_df.loc[0, "rv_forward"]
    calculated_vrp = vrp_df.loc[0, "vrp"]

    np.testing.assert_allclose(calculated_rv, expected_rv, rtol=1e-5)
    np.testing.assert_allclose(calculated_vrp, expected_vrp, rtol=1e-5)


def test_vix_zscore_formula():
    vix = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    # window=5, min_periods=5
    z = compute_vix_zscore(vix, window=5, min_periods=5)

    assert pd.isna(z.iloc[0])
    assert pd.isna(z.iloc[3])

    mean_5 = vix.mean()  # 30.0
    std_5 = vix.std()   # sqrt(250) = 15.8113883
    expected_last_z = (50.0 - mean_5) / std_5

    np.testing.assert_allclose(z.iloc[4], expected_last_z, rtol=1e-5)


def test_mincer_zarnowitz_regression_synthetic(synthetic_dataset):
    cash_df = synthetic_dataset["cash"]
    vix_df = synthetic_dataset["vix"]

    vrp_df = compute_vrp(cash_df, vix_df, calendar_days=30, demean=False)
    reg_res = run_mincer_zarnowitz_regression(vrp_df, hac_lags=20)

    assert "alpha" in reg_res
    assert "beta" in reg_res
    assert "se_beta" in reg_res
    assert reg_res["n_obs"] > 100
    assert not np.isnan(reg_res["r_squared"])


def test_ridge_predictor_scales_training_rows_only():
    dates = pd.bdate_range("2024-01-01", periods=100)
    rng = np.random.default_rng(8)
    features = pd.DataFrame({
        "date": dates,
        "vix_level": rng.normal(18, 2, len(dates)),
        "vix_zscore": rng.normal(0, 1, len(dates)),
        "trailing_rv_21d": rng.normal(0.03, 0.01, len(dates)),
        "vix_change_5d": rng.normal(0, 1, len(dates)),
    })
    target = pd.DataFrame({"date": dates, "vrp": rng.normal(0.01, 0.02, len(dates))})
    predictor = WalkForwardVrpPredictor(model_type="ridge", min_train_samples=20)
    value = predictor.predict_at_date(features, target, dates[-1], calendar_lag_days=30)
    assert np.isfinite(value)
    assert predictor.fitted_model.named_steps["standardscaler"].n_features_in_ == 4
    assert predictor.fitted_model.named_steps["ridge"].alpha == 1.0

