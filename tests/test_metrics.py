"""Tests for quantitative risk and performance metrics on known benchmark vectors."""

import pytest
import numpy as np
import pandas as pd

from vrp.backtest.metrics import compute_performance_metrics, fixed_capital_returns


def test_metrics_on_known_returns():
    """
    Test additive fixed-capital return, vol, Sharpe, and drawdown:
    Returns: 12 months with constant +2% return per month.
    Total return = 12 * 2% = 24%
    Annualized return = 24%
    Vol = 0 (std = 0)
    Max Drawdown = 0.0%
    Worst month = 2.0%
    Hit rate = 100.0%
    """
    rets = np.full(12, 0.02)
    ts = compute_performance_metrics(rets, risk_free_rate=0.0)

    expected_tot = 12 * 0.02
    np.testing.assert_allclose(ts.total_return, expected_tot, rtol=1e-5)
    np.testing.assert_allclose(ts.annualized_return, expected_tot, rtol=1e-5)
    np.testing.assert_allclose(ts.annualized_vol, 0.0, atol=1e-6)
    np.testing.assert_allclose(ts.max_drawdown, 0.0, atol=1e-6)
    assert ts.hit_rate_pct == 100.0


def test_drawdown_calculation():
    """
    Returns sequence: [+10%, -20%, +10%]
    Additive fixed-capital equity: 1.0 -> 1.10 -> 0.90 -> 1.00
    Peak: 1.10
    Trough: 0.88
    Drawdown from peak = (0.90 - 1.10) / 1.10
    """
    rets = np.array([0.10, -0.20, 0.10])
    ts = compute_performance_metrics(rets, risk_free_rate=0.0)

    np.testing.assert_allclose(ts.max_drawdown, (0.90 / 1.10) - 1.0, rtol=1e-5)
    np.testing.assert_allclose(ts.worst_month_return, -0.20, rtol=1e-5)
    np.testing.assert_allclose(ts.hit_rate_pct, (2.0 / 3.0) * 100.0, rtol=1e-5)


def test_cvar_5pct_and_sortino():
    """Verify CVaR is less than or equal to mean return, and Sortino penalizes downside."""
    np.random.seed(42)
    rets = np.random.normal(0.01, 0.05, 100)
    ts = compute_performance_metrics(rets, risk_free_rate=0.05)

    assert ts.cvar_5pct < np.mean(rets)
    assert ts.annualized_vol > 0
    assert not np.isnan(ts.sortino_ratio)
    assert not np.isnan(ts.sharpe_ratio)


def test_fixed_capital_returns_hand_computed_example():
    pnl = np.array([100.0, -50.0, 50.0])
    returns = fixed_capital_returns(pnl, fixed_capital=1000.0)
    np.testing.assert_allclose(returns, [0.10, -0.05, 0.05])

    metrics = compute_performance_metrics(returns, pnl_series=pnl, risk_free_rate=0.0)
    expected_equity = 1.0 + np.cumsum([0.10, -0.05, 0.05])
    np.testing.assert_allclose(metrics.total_return, 0.10)
    np.testing.assert_allclose(metrics.max_drawdown, (expected_equity[1] / 1.10) - 1.0)


def test_three_sharpe_definitions_are_reported():
    pnl = np.array([1000.0, -500.0, 750.0])
    returns = fixed_capital_returns(pnl, fixed_capital=100000.0)
    trade_meta = pd.DataFrame({
        "margin_required": [20000.0, 20000.0, 20000.0],
    })

    metrics = compute_performance_metrics(
        returns,
        pnl_series=pnl,
        trade_meta=trade_meta,
        fixed_capital=100000.0,
        risk_free_rate=0.065,
        cash_yield_rate=0.04,
    )

    assert np.isfinite(metrics.fixed_capital_sharpe)
    assert np.isfinite(metrics.margin_sharpe_excess_zero)
    assert np.isfinite(metrics.fixed_plus_cash_yield_sharpe)
    assert metrics.fixed_capital_sharpe != metrics.margin_sharpe_excess_zero
    assert metrics.to_dict()["option_pnl_sharpe_no_rf"] == metrics.sharpe_ratio
    assert metrics.to_dict()["collateral_yield_excess_rf_sharpe"] == metrics.fixed_plus_cash_yield_sharpe

