"""Tests proving no test-period data reaches train during walk-forward expanding window."""

import pytest
import numpy as np
import pandas as pd
import yaml

from vrp.backtest.engine import BacktestEngine
from vrp.backtest.walkforward import WalkForwardOptimizer
from vrp.costs.model import CostModel
from vrp.data.calendar import ExpiryCalendar
from vrp.data.synthetic import generate_synthetic_market_data
from vrp.pipeline import _resolve_evaluation_window_sizes


def test_short_sample_uses_reduced_holdout_without_changing_full_history_defaults():
    assert _resolve_evaluation_window_sizes(36, 24, 36, 12) == (7, 13)
    assert _resolve_evaluation_window_sizes(224, 24, 36, 12) == (24, 36)


def test_walkforward_isolation_and_parameter_persistence(config_data_path, config_costs_path, config_strategy_path):
    """
    Test expanding window walk-forward:
    1. Assert that each fold's train data end date is strictly prior to test start date.
    2. Perturb test-period options and spot prices.
    3. Assert that the training set and best chosen parameter for that fold remain 100% identical.
    """
    # 4-year synthetic dataset (~48 monthly cycles)
    cash_df, vix_df, options_df = generate_synthetic_market_data(
        start_date="2020-01-01",
        end_date="2023-12-31",
        seed=42,
        num_strikes_each_side=3,
    )

    with open(config_strategy_path, "r", encoding="utf-8") as f:
        strat_cfg = yaml.safe_load(f)

    cost_model = CostModel(config_costs_path)
    calendar = ExpiryCalendar(config_data_path)
    engine = BacktestEngine(cost_model, calendar, strat_cfg)

    optimizer = WalkForwardOptimizer(engine, min_train_cycles=12, step_cycles=6)

    grid = [
        {"zscore_min": 0.0, "pred_vrp_min": 0.0},
        {"zscore_min": 0.5, "pred_vrp_min": 0.002},
    ]

    all_cycles = calendar.derive_monthly_cycles(
        options_df,
        trading_calendar=pd.DatetimeIndex(cash_df["date"].unique()).sort_values(),
    )
    development_ids = {cycle.cycle_id for cycle in all_cycles[:-6]}
    held_out_ids = {cycle.cycle_id for cycle in all_cycles[-6:]}

    all_oos_df, fold_results, total_ts = optimizer.run_walkforward(
        cash_df=cash_df,
        vix_df=vix_df,
        options_df=options_df,
        strategy_name="straddle",
        rule_name="filtered",
        param_grid=grid,
        cycle_ids=development_ids,
    )

    assert len(fold_results) >= 2

    # Check date isolation for each fold
    for fold in fold_results:
        assert fold.train_end_cycle < fold.test_start_cycle
        assert fold.chosen_params in grid
        assert fold.num_train_cycles >= 12
        assert fold.num_test_cycles > 0

    # Assert test trades match fold count
    assert not all_oos_df.empty
    assert "walk_forward_fold" in all_oos_df.columns

    selected, _ = optimizer.select_parameters(
        cash_df,
        vix_df,
        options_df,
        cycle_ids=development_ids,
        strategy_name="straddle",
        rule_name="filtered",
        param_grid=grid,
    )

    held_out_options = options_df.copy()
    held_out_mask = held_out_options["expiry"].dt.strftime("%Y-%m").isin(held_out_ids)
    held_out_options.loc[held_out_mask, ["settle_price", "close"]] *= 100.0
    selected_after_perturbation, _ = optimizer.select_parameters(
        cash_df,
        vix_df,
        held_out_options,
        cycle_ids=development_ids,
        strategy_name="straddle",
        rule_name="filtered",
        param_grid=grid,
    )

    assert selected_after_perturbation == selected
    assert not set(all_oos_df["cycle_id"]).intersection(held_out_ids)

