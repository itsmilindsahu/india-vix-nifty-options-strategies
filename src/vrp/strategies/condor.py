"""Iron Condor Strategy: Sells OTM Call & Put spread with long wing protection."""

import logging
from typing import Optional
import numpy as np
import pandas as pd

from vrp.data.calendar import ExpiryCycle
from vrp.pricing.bs import bs_price
from vrp.pricing.chain import get_condor_strikes, lookup_option_quote
from vrp.strategies.base import BaseStrategy, StrategyTrade, TradeLeg

logger = logging.getLogger(__name__)


class IronCondorStrategy(BaseStrategy):
    """
    Iron Condor Strategy:
    Short strikes at +/- k * sigma_entry where sigma_entry = S_0 * (VIX / 100) * sqrt(T / 365).
    Wings placed wing_sigma_offset further out.
    Consists of 4 legs:
      1. Short Call (K_SC, -1)
      2. Long Call wing (K_LC, +1)
      3. Short Put (K_SP, -1)
      4. Long Put wing (K_LP, +1)
    """

    def __init__(self, config: Optional[dict] = None):
        super().__init__("condor", config or {})
        self.k_sigma = float(self.config.get("k_sigma", 1.0))
        self.wing_sigma_offset = float(self.config.get("wing_sigma_offset", 1.0))
        self.strike_step = int(self.config.get("strike_step", 50))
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

        strikes = get_condor_strikes(
            spot=spot_entry,
            vix=vix_entry,
            days_to_expiry=float(cycle.calendar_days_to_expiry),
            k_sigma=self.k_sigma,
            wing_offset_sigma=self.wing_sigma_offset,
            strike_step=self.strike_step,
        )

        k_sc = strikes["short_call"]
        k_lc = strikes["long_call"]
        k_sp = strikes["short_put"]
        k_lp = strikes["long_put"]

        # Lookup quotes for all 4 legs
        leg_configs = [
            ("CE", k_sc, -1, "Short Call"),
            ("CE", k_lc, 1, "Long Call"),
            ("PE", k_sp, -1, "Short Put"),
            ("PE", k_lp, 1, "Long Put"),
        ]

        legs = []
        is_simulated_bs = self.config.get("data_mode") == "simulated_bs"
        time_to_expiry = max(cycle.calendar_days_to_expiry / 365.0, 1.0 / 365.0)
        for opt_type, strike, direction, label in leg_configs:
            if is_simulated_bs:
                premium = float(
                    bs_price(
                        spot_entry,
                        strike,
                        time_to_expiry,
                        float(self.config.get("risk_free_rate", 0.065)),
                        max(vix_entry / 100.0, 0.0001),
                        option_type=opt_type,
                    )
                )
                contracts = 0
                open_interest = 0
            else:
                quote = lookup_option_quote(
                    bhavcopy_df,
                    date=cycle.entry_actual_date,
                    expiry=cycle.expiry_date,
                    strike=strike,
                    option_type=opt_type,
                    price_field=self.price_field,
                    min_contracts=self.min_contracts,
                    min_open_interest=self.min_open_interest,
                )
                if quote is None or quote["price"] <= 0:
                    trade.skipped = True
                    trade.skip_reason = f"Missing or zero-priced {label} strike {strike} on {cycle.entry_actual_date.date()}"
                    logger.info("Trade skipped: %s", trade.skip_reason)
                    return trade
                premium = quote["price"]
                contracts = quote["contracts"]
                open_interest = quote["open_interest"]

            # Expiry settlement price = intrinsic
            if opt_type == "CE":
                intrinsic = max(spot_expiry - strike, 0.0)
            else:
                intrinsic = max(strike - spot_expiry, 0.0)

            leg = TradeLeg(
                option_type=opt_type,
                strike=strike,
                direction=direction,
                entry_price=premium,
                exit_price=intrinsic,
                qty=total_qty,
                contracts=contracts,
                open_interest=open_interest,
                spread_proxy=quote.get("spread_proxy", 0.0) if not is_simulated_bs else 0.0,
            )
            legs.append(leg)

        trade.legs = legs

        # Net cash flow calculations
        # Net entry cash: received from shorts minus paid for longs
        trade.gross_entry_cash = sum(
            (-leg.direction) * leg.entry_price * leg.qty for leg in legs
        )
        trade.gross_exit_cash = sum(
            (-leg.direction) * leg.exit_price * leg.qty for leg in legs
        )
        trade.gross_pnl = sum(leg.gross_pnl for leg in legs)

        return trade

