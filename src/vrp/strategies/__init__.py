"""Strategies and Execution Rules for VRP."""

from vrp.strategies.base import BaseStrategy, StrategyTrade, TradeLeg
from vrp.strategies.straddle import ShortAtmStraddleStrategy
from vrp.strategies.condor import IronCondorStrategy
from vrp.strategies.rules import (
    RuleDecision,
    evaluate_always_sell,
    evaluate_filtered,
    evaluate_vix_scaled,
    evaluate_vix_scaled_neutral,
)
from vrp.strategies.sizing import calculate_trade_margin, populate_capital_and_returns

__all__ = [
    "BaseStrategy",
    "StrategyTrade",
    "TradeLeg",
    "ShortAtmStraddleStrategy",
    "IronCondorStrategy",
    "RuleDecision",
    "evaluate_always_sell",
    "evaluate_filtered",
    "evaluate_vix_scaled",
    "evaluate_vix_scaled_neutral",
    "calculate_trade_margin",
    "populate_capital_and_returns",
]

