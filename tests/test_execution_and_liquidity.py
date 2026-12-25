"""Tests for P1.3 execution timing (t vs t+1), liquidity filters, and pct slippage."""

import logging
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from vrp.backtest.engine import BacktestEngine
from vrp.costs.model import CostModel
from vrp.data.calendar import ExpiryCalendar
from vrp.pricing.chain import lookup_option_quote
from vrp.strategies.base import StrategyTrade, TradeLeg


def test_lookup_option_quote_rejects_low_volume_and_oi_with_log(caplog):
    chain = pd.DataFrame([
        {
            "date": pd.Timestamp("2025-01-02"),
            "expiry": pd.Timestamp("2025-01-30"),
            "strike": 24000.0,
            "option_type": "CE",
            "settle_price": 320.0,
            "close": 320.0,
            "open": 315.0,
            "contracts": 0,
            "open_interest": 500,
        },
        {
            "date": pd.Timestamp("2025-01-02"),
            "expiry": pd.Timestamp("2025-01-30"),
            "strike": 24000.0,
            "option_type": "PE",
            "settle_price": 280.0,
            "close": 280.0,
            "open": 275.0,
            "contracts": 25,
            "open_interest": 0,
        },
    ])

    with caplog.at_level(logging.WARNING):
        ce_q = lookup_option_quote(
            chain, pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-30"), 24000.0, "CE",
            min_contracts=1, min_open_interest=1,
        )
        pe_q = lookup_option_quote(
            chain, pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-30"), 24000.0, "PE",
            min_contracts=1, min_open_interest=1,
        )

    assert ce_q is None
    assert pe_q is None
    assert "contracts 0 below minimum 1" in caplog.text
    assert "open interest 0 below minimum 1" in caplog.text


def test_slippage_bps_charges_percentage_of_premium():
    root = Path(__file__).resolve().parents[1]
    cost_model = CostModel(root / "config" / "costs.yaml")
    trade = StrategyTrade(
        cycle_id="2025-01",
        strategy_name="straddle",
        rule_name="always_sell",
        entry_date=pd.Timestamp("2025-01-02"),
        expiry_date=pd.Timestamp("2025-01-30"),
        spot_entry=24000.0,
        spot_expiry=24000.0,
        vix_entry=14.0,
        vix_zscore=0.0,
        predicted_vrp=0.01,
        num_lots=1,
        lot_size=25,
        total_qty=25,
        legs=[
            TradeLeg("CE", 24000.0, -1, 200.0, 0.0, 25),
            TradeLeg("PE", 24000.0, -1, 100.0, 0.0, 25),
        ],
    )
    cb = cost_model.compute_trade_costs(trade, slippage_bps=100)  # 1.00% of premium
    expected_slippage = (200.0 * 0.01 + 100.0 * 0.01) * 25
    assert cb.slippage == pytest.approx(expected_slippage)


def test_entry_delay_t_plus_1_signals_at_t_and_fills_at_t_plus_1():
    root = Path(__file__).resolve().parents[1]
    cost_model = CostModel(root / "config" / "costs.yaml")
    calendar = ExpiryCalendar(root / "config" / "data.yaml")
    dates = pd.bdate_range("2025-02-03", "2025-03-27")
    cash_df = pd.DataFrame({
        "date": dates,
        "close": np.linspace(23000.0, 23500.0, len(dates)),
    })
    vix_df = pd.DataFrame({
        "date": dates,
        "close": np.full(len(dates), 15.0),
    })

    # March 2025 last Thursday is 2025-03-27
    exp_dt = pd.Timestamp("2025-03-27")
    rows = []
    for dt, spot in zip(dates, cash_df["close"]):
        strike = round(spot / 50.0) * 50.0
        for opt_type in ("CE", "PE"):
            rows.append({
                "date": dt,
                "expiry": exp_dt,
                "strike": strike,
                "option_type": opt_type,
                "settle_price": 250.0,
                "close": 250.0,
                "open": 250.0,
                "contracts": 100,
                "open_interest": 1000,
                "instrument": "OPTIDX",
                "data_mode": "real_options",
            })
        rows.append({
            "date": dt,
            "expiry": exp_dt,
            "strike": 0.0,
            "option_type": "",
            "settle_price": spot,
            "close": spot,
            "open": spot,
            "contracts": 100,
            "open_interest": 1000,
            "instrument": "FUTIDX",
            "data_mode": "real_options",
        })
    options_df = pd.DataFrame(rows)

    cfg = {
        "target_entry_offset_days": 30,
        "strike_step": 50,
        "capital": {"fixed_capital_inr": 5000000.0, "base_lots": 1},
        "liquidity": {"real_options": {"min_contracts": 1, "min_open_interest": 1}},
    }
    engine = BacktestEngine(cost_model=cost_model, calendar=calendar, config=cfg)

    t0_df, _ = engine.run_backtest(cash_df, vix_df, options_df, entry_delay_days=0)
    t1_df, _ = engine.run_backtest(cash_df, vix_df, options_df, entry_delay_days=1)

    assert len(t0_df) == 1 and len(t1_df) == 1
    assert t1_df["entry_date"].iloc[0] > t0_df["entry_date"].iloc[0]
    assert t1_df["spot_entry"].iloc[0] > t0_df["spot_entry"].iloc[0]
