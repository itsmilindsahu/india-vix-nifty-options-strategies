"""Base classes and data structures for derivative trading strategies."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from vrp.data.calendar import ExpiryCycle


@dataclass
class TradeLeg:
    """Represents a single option leg in a multi-leg structure."""
    option_type: str        # 'CE' or 'PE'
    strike: float
    direction: int          # -1 for Short (sell), +1 for Long (buy)
    entry_price: float      # Premium at entry per unit
    exit_price: float       # Intrinsic or settlement price at expiry per unit
    qty: int                # Total number of contract units (lots * lot_size)
    contracts: int = 0      # Volume traded at entry in market
    open_interest: int = 0  # OI at entry
    spread_proxy: float = 0.0  # Observed high-low spread proxy per premium unit

    @property
    def gross_pnl(self) -> float:
        """
        Gross P&L = direction * (exit_price - entry_price) * qty
        For short (-1): (entry_price - exit_price) * qty
        For long (+1): (exit_price - entry_price) * qty
        """
        return float(self.direction * (self.exit_price - self.entry_price) * self.qty)

    @property
    def entry_premium_turnover(self) -> float:
        """Absolute premium turnover at entry."""
        return float(self.entry_price * self.qty)

    @property
    def exit_premium_turnover(self) -> float:
        """Absolute premium turnover at exit."""
        return float(self.exit_price * self.qty)


@dataclass
class StrategyTrade:
    """Full lifecycle record of a monthly option trade cycle."""
    cycle_id: str
    strategy_name: str                     # 'straddle' or 'condor'
    rule_name: str                         # 'always_sell', 'filtered', 'vix_scaled'
    entry_date: pd.Timestamp
    expiry_date: pd.Timestamp
    spot_entry: float
    spot_expiry: float
    vix_entry: float
    vix_zscore: float
    predicted_vrp: float
    num_lots: int
    lot_size: int
    total_qty: int
    legs: List[TradeLeg] = field(default_factory=list)
    skipped: bool = False
    skip_reason: str = ""

    # Financials (Gross)
    gross_entry_cash: float = 0.0          # Net cash received at entry (credits - debits)
    gross_exit_cash: float = 0.0           # Net cash paid at exit (settlement debits - credits)
    gross_pnl: float = 0.0

    # Friction & Net Financials (Populated by Cost Model)
    brokerage: float = 0.0
    stt: float = 0.0
    exchange_fee: float = 0.0
    sebi_fee: float = 0.0
    stamp_duty: float = 0.0
    gst: float = 0.0
    slippage: float = 0.0
    total_costs: float = 0.0
    net_pnl: float = 0.0

    # Capital & Performance metrics
    margin_required: float = 0.0
    fixed_capital: float = 0.0
    return_on_margin: float = 0.0
    return_on_capital: float = 0.0
    is_synthetic: bool = False


class BaseStrategy(ABC):
    """Abstract Strategy interface."""

    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config

    @abstractmethod
    def construct_trade(
        self,
        cycle: ExpiryCycle,
        bhavcopy_df: pd.DataFrame,
        spot_entry: float,
        spot_expiry: float,
        vix_entry: float,
        vix_zscore: float,
        predicted_vrp: float,
        num_lots: int,
        rule_name: str = "always_sell",
    ) -> StrategyTrade:
        """Build and price trade legs for a monthly cycle."""
        pass

