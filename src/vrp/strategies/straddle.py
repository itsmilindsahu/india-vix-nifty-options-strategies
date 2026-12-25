"""Short ATM Straddle Strategy: Sells ATM Call and Put at entry, holds to monthly expiry."""

import logging
from typing import Optional
import numpy as np
import pandas as pd

from vrp.data.calendar import ExpiryCycle
from vrp.pricing.chain import get_atm_strike, lookup_option_quote
from vrp.strategies.base import BaseStrategy, StrategyTrade, TradeLeg

logger = logging.getLogger(__name__)


class ShortAtmStraddleStrategy(BaseStrategy):
    """
    Short ATM Straddle:
    Sells 1 ATM Call and 1 ATM Put at the entry date close (~30 days to expiry).
    At expiry, both options settle at intrinsic value against official Nifty closing value.
    """

    def __init__(self, config: Optional[dict] = None):
        super().__init__("straddle", config or {})
        self.strike_step = self.config.get("strike_step", 50)
        self.price_field = self.config.get("price_field", "settle_price")
        self.min_contracts = int(self.config.get("min_contracts", 0))
        self.min_open_interest = int(self.config.get("min_open_interest", 0))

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
        lot_size = cycle.lot_size
        total_qty = num_lots * lot_size
        atm_strike = get_atm_strike(spot_entry, step=self.strike_step)

        trade = StrategyTrade(
            cycle_id=cycle.cycle_id,
            strategy_name=self.name,
            rule_name=rule_name,
            entry_date=cycle.entry_actual_date,
            expiry_date=cycle.expiry_date,
            spot_entry=spot_entry,
            spot_expiry=spot_expiry,
            vix_entry=vix_entry,
            vix_zscore=vix_zscore,
            predicted_vrp=predicted_vrp,
            num_lots=num_lots,
            lot_size=lot_size,
            total_qty=total_qty,
        )

        # Lookup Call and Put quotes at entry
        ce_entry = lookup_option_quote(
            bhavcopy_df,
            date=cycle.entry_actual_date,
            expiry=cycle.expiry_date,
            strike=atm_strike,
            option_type="CE",
            price_field=self.price_field,
            min_contracts=self.min_contracts,
            min_open_interest=self.min_open_interest,
        )
        pe_entry = lookup_option_quote(
            bhavcopy_df,
            date=cycle.entry_actual_date,
            expiry=cycle.expiry_date,
            strike=atm_strike,
            option_type="PE",
            price_field=self.price_field,
            min_contracts=self.min_contracts,
            min_open_interest=self.min_open_interest,
        )

        # Check liquidity / quote existence
        if ce_entry is None or ce_entry["price"] <= 0:
            trade.skipped = True
            trade.skip_reason = f"Missing or zero-priced ATM CE strike {atm_strike} on {cycle.entry_actual_date.date()}"
            logger.info("Trade skipped: %s", trade.skip_reason)
            return trade

        if pe_entry is None or pe_entry["price"] <= 0:
            trade.skipped = True
            trade.skip_reason = f"Missing or zero-priced ATM PE strike {atm_strike} on {cycle.entry_actual_date.date()}"
            logger.info("Trade skipped: %s", trade.skip_reason)
            return trade

        # Expiry intrinsic settlement values
        # Call intrinsic: max(S_T - K, 0)
        # Put intrinsic: max(K - S_T, 0)
        ce_intrinsic = max(spot_expiry - atm_strike, 0.0)
        pe_intrinsic = max(atm_strike - spot_expiry, 0.0)

        call_leg = TradeLeg(
            option_type="CE",
            strike=atm_strike,
            direction=-1,  # Short
            entry_price=ce_entry["price"],
            exit_price=ce_intrinsic,
            qty=total_qty,
            contracts=ce_entry["contracts"],
            open_interest=ce_entry["open_interest"],
            spread_proxy=ce_entry.get("spread_proxy", 0.0),
        )

        put_leg = TradeLeg(
            option_type="PE",
            strike=atm_strike,
            direction=-1,  # Short
            entry_price=pe_entry["price"],
            exit_price=pe_intrinsic,
            qty=total_qty,
            contracts=pe_entry["contracts"],
            open_interest=pe_entry["open_interest"],
            spread_proxy=pe_entry.get("spread_proxy", 0.0),
        )

        trade.legs = [call_leg, put_leg]

        # Calculate gross cash flows
        trade.gross_entry_cash = (call_leg.entry_price + put_leg.entry_price) * total_qty
        trade.gross_exit_cash = (call_leg.exit_price + put_leg.exit_price) * total_qty
        trade.gross_pnl = call_leg.gross_pnl + put_leg.gross_pnl

        return trade

