"""Capital Allocation and Margin Proxy Sizing Module."""

from typing import Dict, Optional, Tuple
import numpy as np

from vrp.strategies.base import StrategyTrade


def calculate_trade_margin(
    trade: StrategyTrade,
    margin_proxy_pct: float = 0.20,
    wing_discount_pct: float = 0.50,
) -> float:
    """
    Calculate margin requirement proxy for option structures:
    - Naked Short Straddle: Under exchange SPAN rules, naked index options require ~15-22% notional.
      Proxy: margin_proxy_pct * spot_entry * total_qty
    - Iron Condor: Defined risk structure gives substantial SPAN margin relief.
      Proxy: wing_discount_pct * margin_proxy_pct * spot_entry * total_qty
      
    TODO: Exchange SPAN margin is portfolio- and scenario-dependent. We model margin as a configurable
    percentage of underlying notional with defined-risk offsets.
    """
    if trade.skipped or trade.total_qty == 0:
        return 0.0

    notional = trade.spot_entry * trade.total_qty

    if trade.strategy_name == "condor":
        margin = notional * margin_proxy_pct * wing_discount_pct
    else:  # straddle or naked short
        margin = notional * margin_proxy_pct

    return float(margin)


def populate_capital_and_returns(
    trade: StrategyTrade,
    fixed_capital: float = 5000000.0,
    margin_proxy_pct: float = 0.20,
    wing_discount_pct: float = 0.50,
) -> None:
    """Populate capital figures and compute return on margin and fixed capital."""
    trade.fixed_capital = float(fixed_capital)
    trade.margin_required = calculate_trade_margin(
        trade, margin_proxy_pct=margin_proxy_pct, wing_discount_pct=wing_discount_pct
    )

    if trade.skipped:
        trade.return_on_margin = 0.0
        trade.return_on_capital = 0.0
        return

    # Return on margin (monthly % return)
    if trade.margin_required > 0:
        trade.return_on_margin = float(trade.net_pnl / trade.margin_required)
    else:
        trade.return_on_margin = 0.0

    # Return on fixed notional capital
    if trade.fixed_capital > 0:
        trade.return_on_capital = float(trade.net_pnl / trade.fixed_capital)
    else:
        trade.return_on_capital = 0.0

