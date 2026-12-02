"""Tests strictly asserting that future prices and returns do NOT leak into signals at time t."""

import pytest
import numpy as np
import pandas as pd

from vrp.signals.predict import WalkForwardVrpPredictor, build_signal_features
from vrp.signals.vrp import compute_vrp
from vrp.signals.zscore import compute_vix_zscore
from vrp.backtest.engine import BacktestEngine
from vrp.costs.model import CostModel
from vrp.data.calendar import ExpiryCalendar


def test_future_perturbation_does_not_affect_signals_at_t(synthetic_dataset):
    """
    Test zero look-ahead:
    1. Compute signals at time t on original series.
    2. Perturb all future cash closes and VIX values strictly after date t.
    3. Recompute signals and assert that all signal values at date t are identical.
    """
    cash_df = synthetic_dataset["cash"].copy()
    vix_df = synthetic_dataset["vix"].copy()

    # Pick an evaluation date t in the middle of the sample
    mid_idx = len(cash_df) // 2
    eval_date = cash_df.loc[mid_idx, "date"]

    # 1. Base signals at time t
    features_base = build_signal_features(cash_df, vix_df, zscore_window=100, trailing_rv_window=21)
    row_base = features_base[features_base["date"] == eval_date].iloc[0]

    # Target forward VRP (this DOES change when future changes, because it's a forward label)
    vrp_base = compute_vrp(cash_df, vix_df, calendar_days=30)
    predictor = WalkForwardVrpPredictor(model_type="ridge", alpha=1.0, min_train_samples=30)
    pred_base = predictor.predict_at_date(features_base, vrp_base, eval_date, calendar_lag_days=30)

    # 2. Perturb FUTURE data (strictly after eval_date)
    cash_perturbed = cash_df.copy()
    vix_perturbed = vix_df.copy()

    future_mask_cash = cash_perturbed["date"] > eval_date
    future_mask_vix = vix_perturbed["date"] > eval_date

    # Add 50% shock to future cash prices and double future VIX
    cash_perturbed.loc[future_mask_cash, "close"] *= 1.50
    vix_perturbed.loc[future_mask_vix, "close"] *= 2.00

    # 3. Recompute signals on perturbed future dataset
    features_perturbed = build_signal_features(cash_perturbed, vix_perturbed, zscore_window=100, trailing_rv_window=21)
    row_perturbed = features_perturbed[features_perturbed["date"] == eval_date].iloc[0]

    # Recompute walk-forward prediction at eval_date
    vrp_perturbed = compute_vrp(cash_perturbed, vix_perturbed, calendar_days=30)
    pred_perturbed = predictor.predict_at_date(features_perturbed, vrp_perturbed, eval_date, calendar_lag_days=30)

    # 4. ASSERT EXACT EQUALITY AT TIME t
    np.testing.assert_allclose(row_base["vix_level"], row_perturbed["vix_level"])
    np.testing.assert_allclose(row_base["vix_zscore"], row_perturbed["vix_zscore"])
    np.testing.assert_allclose(row_base["trailing_rv_21d"], row_perturbed["trailing_rv_21d"])
    np.testing.assert_allclose(row_base["vix_change_5d"], row_perturbed["vix_change_5d"])

    # Predictor at eval_date must only train on matured observations (s <= eval_date - 30d)
    # Since future was only perturbed strictly after eval_date, the training set for predicting
    # at eval_date is completely untouched!
    np.testing.assert_allclose(pred_base, pred_perturbed, rtol=1e-7)


def test_engine_logs_warmup_when_filtered_signal_is_nan(
    synthetic_dataset,
    config_data_path,
    config_costs_path,
    config_strategy_path,
):
    import yaml

    with open(config_strategy_path, "r", encoding="utf-8") as file:
        strategy_config = yaml.safe_load(file)
    engine = BacktestEngine(
        CostModel(config_costs_path),
        ExpiryCalendar(config_data_path),
        strategy_config,
    )

    trades, _ = engine.run_backtest(
        cash_df=synthetic_dataset["cash"],
        vix_df=synthetic_dataset["vix"],
        options_df=synthetic_dataset["options"],
        strategy_name="straddle",
        rule_name="filtered",
    )

    assert not trades.empty
    assert trades.iloc[0]["skipped"]
    assert "warm-up" in trades.iloc[0]["skip_reason"]
    assert np.isnan(trades.iloc[0]["predicted_vrp"])

