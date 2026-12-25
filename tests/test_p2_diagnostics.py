"""Tests for P2 diagnostics: Black-76 pricing, margin stress, matched notional."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vrp.experiments.p2_diagnostics import (
    compute_black76_error_table,
    compute_margin_stress,
    compute_matched_notional_comparison,
)
from vrp.pricing.bs import black76_price, bs_price


def test_black76_matches_bs_when_forward_is_spot_carry():
    s, k, t, r, vol = 24000.0, 24000.0, 30.0 / 365.0, 0.065, 0.15
    fwd = s * np.exp(r * t)
    assert np.isclose(black76_price(fwd, k, t, r, vol, "CE"), bs_price(s, k, t, r, vol, "CE"), atol=1e-6)
    assert np.isclose(black76_price(fwd, k, t, r, vol, "PE"), bs_price(s, k, t, r, vol, "PE"), atol=1e-6)


def test_black76_error_table_and_margin_stress():
    trades = pd.DataFrame(
        [
            {
                "cycle_id": "2025-01",
                "entry_date": "2024-12-31",
                "expiry_date": "2025-01-30",
                "spot_entry": 24000.0,
                "vix_entry": 15.0,
                "num_lots": 1,
                "lot_size": 25,
                "total_qty": 25.0,
                "gross_entry_cash": 25.0 * 700.0,
                "net_pnl": 5000.0,
                "fixed_capital": 5_000_000.0,
                "skipped": False,
            }
        ]
    )
    options = pd.DataFrame(
        [
            {"date": "2024-12-31", "expiry": "2025-01-30", "instrument": "IDO", "option_type": "CE", "strike": 24000.0, "settle_price": 400.0},
            {"date": "2024-12-31", "expiry": "2025-01-30", "instrument": "IDO", "option_type": "PE", "strike": 24000.0, "settle_price": 300.0},
            {"date": "2025-01-15", "expiry": "2025-01-30", "instrument": "IDO", "option_type": "CE", "strike": 24000.0, "settle_price": 900.0},
            {"date": "2025-01-15", "expiry": "2025-01-30", "instrument": "IDO", "option_type": "PE", "strike": 24000.0, "settle_price": 100.0},
            {"date": "2025-01-30", "expiry": "2025-01-30", "instrument": "IDO", "option_type": "CE", "strike": 24000.0, "settle_price": 24500.0},
            {"date": "2025-01-30", "expiry": "2025-01-30", "instrument": "IDO", "option_type": "PE", "strike": 24000.0, "settle_price": 24500.0},
        ]
    )
    cash = pd.DataFrame(
        [
            {"date": "2024-12-31", "close": 24000.0},
            {"date": "2025-01-15", "close": 25000.0},
            {"date": "2025-01-30", "close": 24500.0},
        ]
    )
    b76 = compute_black76_error_table(trades, options)
    assert len(b76) == 1
    assert np.isclose(b76.iloc[0]["market_straddle_pts"], 700.0)
    assert b76.iloc[0]["forward_source"] == "spot_carry_proxy"

    stress, mtm = compute_margin_stress(trades, options, cash)
    assert len(stress) == 1
    assert len(mtm) == 3
    # On 2025-01-15 straddle=1000 vs entry=700 => unrealized=-300*25=-7500
    assert np.isclose(stress.iloc[0]["worst_intracycle_pnl_inr"], -7500.0)
    assert stress.iloc[0]["worst_intracycle_date"] == "2025-01-15"


def test_matched_notional_comparison():
    always = pd.DataFrame(
        {"cycle_id": ["2025-01", "2025-02"], "spot_entry": [24000.0, 24000.0], "total_qty": [50.0, 50.0], "net_pnl": [10000.0, -5000.0]}
    )
    scaled = pd.DataFrame(
        {"cycle_id": ["2025-01", "2025-02"], "spot_entry": [24000.0, 24000.0], "total_qty": [100.0, 100.0], "net_pnl": [20000.0, -10000.0]}
    )
    res = compute_matched_notional_comparison(always, scaled)
    assert len(res) == 3
    assert np.isclose(res.iloc[1]["notional_scale_factor"], 2.0)
    assert np.isclose(res.iloc[1]["avg_notional_inr"], res.iloc[2]["avg_notional_inr"])
    assert np.isclose(res.iloc[1]["total_net_pnl_inr"], res.iloc[2]["total_net_pnl_inr"])
