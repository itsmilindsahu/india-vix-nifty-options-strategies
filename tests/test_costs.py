"""Tests for transaction cost model, statutory fees, GST, STT, and slippage sweep."""

import pytest
import numpy as np
import pandas as pd

from vrp.costs.model import CostModel
from vrp.strategies.base import StrategyTrade, TradeLeg


def test_cost_hand_computed_trade(config_costs_path):
    """
    Hand-calculated trade verification for Schedule 3 (Post-Oct 1, 2024).
    2 legs: Short CE at 200, Short PE at 150, Qty = 50.
    Asserts every fee matches exact statutory arithmetic down to 1e-4 INR.
    """
    cost_model = CostModel(config_costs_path)

    trade = StrategyTrade(
        cycle_id="2024-10",
        strategy_name="straddle",
        rule_name="always_sell",
        entry_date=pd.Timestamp("2024-10-15"),
        expiry_date=pd.Timestamp("2024-10-31"),
        spot_entry=25000.0,
        spot_expiry=25000.0,
        vix_entry=14.0,
        vix_zscore=0.1,
        predicted_vrp=0.01,
        num_lots=1,
        lot_size=50,
        total_qty=50,
    )

    leg1 = TradeLeg(
        option_type="CE",
        strike=25000.0,
        direction=-1,
        entry_price=200.0,
        exit_price=0.0,
        qty=50,
    )
    leg2 = TradeLeg(
        option_type="PE",
        strike=25000.0,
        direction=-1,
        entry_price=150.0,
        exit_price=0.0,
        qty=50,
    )
    trade.legs = [leg1, leg2]
    trade.gross_pnl = (200.0 + 150.0) * 50.0  # 17,500.0

    cb = cost_model.compute_trade_costs(trade, slippage_ticks=2.0)

    # Expected values
    expected_brokerage = 40.0
    expected_stt = 0.0010 * (10000.0 + 7500.0)  # 17.50
    expected_exchange = 0.00035 * (10000.0 + 7500.0)  # 6.125
    expected_sebi = 0.000001 * (10000.0 + 7500.0)  # 0.0175
    expected_stamp = 0.0
    expected_slippage = 2.0 * 0.05 * 50.0 * 2  # 10.0
    expected_taxable = expected_brokerage + expected_exchange + expected_sebi
    expected_gst = 0.18 * expected_taxable  # 8.30565
    expected_total = (
        expected_brokerage
        + expected_stt
        + expected_exchange
        + expected_sebi
        + expected_stamp
        + expected_gst
        + expected_slippage
    )

    np.testing.assert_allclose(cb.brokerage, expected_brokerage, rtol=1e-5)
    np.testing.assert_allclose(cb.stt, expected_stt, rtol=1e-5)
    np.testing.assert_allclose(cb.exchange_fee, expected_exchange, rtol=1e-5)
    np.testing.assert_allclose(cb.sebi_fee, expected_sebi, rtol=1e-5)
    np.testing.assert_allclose(cb.stamp_duty, expected_stamp, rtol=1e-5)
    np.testing.assert_allclose(cb.slippage, expected_slippage, rtol=1e-5)
    np.testing.assert_allclose(cb.gst, expected_gst, rtol=1e-5)
    np.testing.assert_allclose(cb.total_costs, expected_total, rtol=1e-5)
    np.testing.assert_allclose(trade.net_pnl, 17500.0 - expected_total, rtol=1e-5)


def test_effective_date_schedule_switching(config_costs_path):
    """Test that cost schedules switch rates across historical cutoff dates."""
    cost_model = CostModel(config_costs_path)

    # 2020: STT sell was 0.05%
    s1 = cost_model.get_schedule_for_date(pd.Timestamp("2020-05-10"))
    assert s1["stt_sell_premium_rate"] == 0.0005

    # 2023: STT sell was 0.0625%
    s2 = cost_model.get_schedule_for_date(pd.Timestamp("2023-08-10"))
    assert s2["stt_sell_premium_rate"] == 0.000625

    # Late 2024: STT sell is 0.10%
    s3 = cost_model.get_schedule_for_date(pd.Timestamp("2024-11-01"))
    assert s3["stt_sell_premium_rate"] == 0.0010

    s4 = cost_model.get_schedule_for_date(pd.Timestamp("2026-03-31"))
    assert s4["stt_sell_premium_rate"] == 0.0010
    s5 = cost_model.get_schedule_for_date(pd.Timestamp("2026-04-01"))
    assert s5["stt_sell_premium_rate"] == 0.0015
    assert s5["stt_exercise_rate"] == 0.0015

    with pytest.raises(ValueError, match="No cost schedule"):
        cost_model.get_schedule_for_date(pd.Timestamp("1900-01-01"))


def test_exercise_stt_uses_expiry_schedule(config_costs_path):
    cost_model = CostModel(config_costs_path)
    trade = StrategyTrade(
        cycle_id="2026-04", strategy_name="long_call", rule_name="test",
        entry_date=pd.Timestamp("2026-03-31"), expiry_date=pd.Timestamp("2026-04-30"),
        spot_entry=25000.0, spot_expiry=26000.0, vix_entry=15.0, vix_zscore=0.0,
        predicted_vrp=0.0, num_lots=1, lot_size=65, total_qty=65,
    )
    trade.legs = [TradeLeg("CE", 25000.0, 1, 100.0, 1000.0, 65)]
    trade.gross_pnl = 58500.0
    breakdown = cost_model.compute_trade_costs(trade)
    assert breakdown.stt == pytest.approx(0.0015 * 1000.0 * 65)


def test_bhav_spread_proxy_replaces_flat_tick(config_costs_path):
    cost_model = CostModel(config_costs_path)
    cost_model.slippage_config["mode"] = "bhav_spread"
    trade = StrategyTrade(
        cycle_id="2025-01",
        strategy_name="straddle",
        rule_name="always_sell",
        entry_date=pd.Timestamp("2024-12-31"),
        expiry_date=pd.Timestamp("2025-01-30"),
        spot_entry=24000.0,
        spot_expiry=24000.0,
        vix_entry=14.0,
        vix_zscore=0.0,
        predicted_vrp=0.0,
        num_lots=1,
        lot_size=75,
        total_qty=75,
    )
    trade.legs = [
        TradeLeg("CE", 24000.0, -1, 100.0, 0.0, 75, spread_proxy=2.0),
        TradeLeg("PE", 24000.0, -1, 100.0, 0.0, 75, spread_proxy=2.0),
    ]
    trade.gross_pnl = 15000.0

    breakdown = cost_model.compute_trade_costs(trade)

    assert breakdown.slippage == 300.0

