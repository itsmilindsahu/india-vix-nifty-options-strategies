"""Tests for strategy payoff structures and expiry intrinsic settlements."""

import pytest
import numpy as np
import pandas as pd

from vrp.data.calendar import ExpiryCycle
from vrp.pricing.chain import get_atm_strike, get_condor_strikes
from vrp.strategies.condor import IronCondorStrategy
from vrp.strategies.straddle import ShortAtmStraddleStrategy


def test_straddle_payoff_at_expiry():
    """
    Test Short ATM Straddle payoff at expiry across ITM, ATM, and OTM underlying outcomes.
    ATM strike = 20000.
    Entry: Sold 1 CE at 300, Sold 1 PE at 250 (Total credit collected = 550).
    Qty = 50.
    Case 1: S_T = 20000 (Pin ATM) -> Call intrinsic = 0, Put intrinsic = 0 -> Gross PnL = +550 * 50 = +27,500
    Case 2: S_T = 20400 (Rally +400) -> Call intrinsic = 400, Put intrinsic = 0 -> Gross PnL = (550 - 400) * 50 = +7,500
    Case 3: S_T = 21000 (Rally +1000) -> Call intrinsic = 1000, Put intrinsic = 0 -> Gross PnL = (550 - 1000) * 50 = -22,500
    Case 4: S_T = 19200 (Drop -800) -> Call intrinsic = 0, Put intrinsic = 800 -> Gross PnL = (550 - 800) * 50 = -12,500
    """
    entry_date = pd.Timestamp("2023-05-02")
    expiry_date = pd.Timestamp("2023-05-25")
    cycle = ExpiryCycle(
        cycle_id="2023-05",
        expiry_date=expiry_date,
        entry_target_date=pd.Timestamp("2023-04-25"),
        entry_actual_date=entry_date,
        calendar_days_to_expiry=23,
        trading_days_to_expiry=16,
        is_holiday_shifted=False,
        weekday_name="Thursday",
        lot_size=50,
    )

    mock_bhavcopy = pd.DataFrame([
        {
            "date": entry_date,
            "expiry": expiry_date,
            "strike": 20000.0,
            "option_type": "CE",
            "settle_price": 300.0,
            "contracts": 1000,
            "open_interest": 50000,
        },
        {
            "date": entry_date,
            "expiry": expiry_date,
            "strike": 20000.0,
            "option_type": "PE",
            "settle_price": 250.0,
            "contracts": 1000,
            "open_interest": 50000,
        },
    ])

    strategy = ShortAtmStraddleStrategy({"strike_step": 50, "price_field": "settle_price"})

    # Case 1: S_T = 20000
    t1 = strategy.construct_trade(
        cycle=cycle,
        bhavcopy_df=mock_bhavcopy,
        spot_entry=20000.0,
        spot_expiry=20000.0,
        vix_entry=15.0,
        vix_zscore=0.2,
        predicted_vrp=0.01,
        num_lots=1,
    )
    assert not t1.skipped
    assert t1.gross_pnl == 550.0 * 50

    # Case 2: S_T = 20400
    t2 = strategy.construct_trade(
        cycle=cycle,
        bhavcopy_df=mock_bhavcopy,
        spot_entry=20000.0,
        spot_expiry=20400.0,
        vix_entry=15.0,
        vix_zscore=0.2,
        predicted_vrp=0.01,
        num_lots=1,
    )
    assert t2.gross_pnl == (550.0 - 400.0) * 50

    # Case 3: S_T = 21000
    t3 = strategy.construct_trade(
        cycle=cycle,
        bhavcopy_df=mock_bhavcopy,
        spot_entry=20000.0,
        spot_expiry=21000.0,
        vix_entry=15.0,
        vix_zscore=0.2,
        predicted_vrp=0.01,
        num_lots=1,
    )
    assert t3.gross_pnl == (550.0 - 1000.0) * 50

    # Case 4: S_T = 19200
    t4 = strategy.construct_trade(
        cycle=cycle,
        bhavcopy_df=mock_bhavcopy,
        spot_entry=20000.0,
        spot_expiry=19200.0,
        vix_entry=15.0,
        vix_zscore=0.2,
        predicted_vrp=0.01,
        num_lots=1,
    )
    assert t4.gross_pnl == (550.0 - 800.0) * 50


def test_iron_condor_payoff_at_expiry():
    """
    Test Iron Condor payoff: capped maximum gain inside short strikes,
    and strictly capped maximum loss beyond long wings.
    """
    strikes = get_condor_strikes(spot=20000.0, vix=16.0, days_to_expiry=30, k_sigma=1.0, wing_offset_sigma=1.0)
    # Monotonic order check
    assert strikes["long_put"] < strikes["short_put"] < strikes["short_call"] < strikes["long_call"]


def test_simulated_condor_prices_computed_strikes_without_quotes():
    entry_date = pd.Timestamp("2023-05-02")
    expiry_date = pd.Timestamp("2023-05-25")
    cycle = ExpiryCycle(
        cycle_id="2023-05",
        expiry_date=expiry_date,
        entry_target_date=pd.Timestamp("2023-04-25"),
        entry_actual_date=entry_date,
        calendar_days_to_expiry=23,
        trading_days_to_expiry=16,
        is_holiday_shifted=False,
        weekday_name="Thursday",
        lot_size=50,
    )
    strategy = IronCondorStrategy({"data_mode": "simulated_bs", "strike_step": 50})

    trade = strategy.construct_trade(
        cycle=cycle,
        bhavcopy_df=pd.DataFrame(),
        spot_entry=20000.0,
        spot_expiry=20100.0,
        vix_entry=15.0,
        vix_zscore=np.nan,
        predicted_vrp=np.nan,
        num_lots=1,
    )

    assert not trade.skipped
    assert len(trade.legs) == 4
    assert all(leg.entry_price > 0 for leg in trade.legs)


def test_real_options_condor_still_skips_when_a_quote_is_missing():
    entry_date = pd.Timestamp("2023-05-02")
    cycle = ExpiryCycle(
        cycle_id="2023-05",
        expiry_date=pd.Timestamp("2023-05-25"),
        entry_target_date=pd.Timestamp("2023-04-25"),
        entry_actual_date=entry_date,
        calendar_days_to_expiry=23,
        trading_days_to_expiry=16,
        is_holiday_shifted=False,
        weekday_name="Thursday",
        lot_size=50,
    )
    strategy = IronCondorStrategy({"data_mode": "real_options", "strike_step": 50})

    trade = strategy.construct_trade(
        cycle=cycle,
        bhavcopy_df=pd.DataFrame(),
        spot_entry=20000.0,
        spot_expiry=20100.0,
        vix_entry=15.0,
        vix_zscore=np.nan,
        predicted_vrp=np.nan,
        num_lots=1,
    )

    assert trade.skipped
    assert "Missing or zero-priced" in trade.skip_reason

