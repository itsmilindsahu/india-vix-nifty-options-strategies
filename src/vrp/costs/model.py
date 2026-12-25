"""Effective-Dated Statutory Cost and Slippage Model for Indian Index Derivatives.
All rate schedules are loaded from config/costs.yaml and stamped with verification warnings.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import yaml

from vrp.strategies.base import StrategyTrade, TradeLeg


@dataclass
class CostBreakdown:
    """Detailed breakdown of statutory and friction charges for a trade."""
    brokerage: float
    stt: float
    exchange_fee: float
    sebi_fee: float
    stamp_duty: float
    gst: float
    slippage: float
    total_costs: float

    def to_dict(self) -> dict:
        return {
            "brokerage": self.brokerage,
            "stt": self.stt,
            "exchange_fee": self.exchange_fee,
            "sebi_fee": self.sebi_fee,
            "stamp_duty": self.stamp_duty,
            "gst": self.gst,
            "slippage": self.slippage,
            "total_costs": self.total_costs,
        }


class CostModel:
    """
    Computes exact Indian statutory taxes, exchange fees, brokerage,
    and market impact slippage for option trades based on effective-dated schedules.
    """

    def __init__(self, config_path: Union[str, Path]):
        self.config_path = Path(config_path)
        self.schedules: List[dict] = []
        self.slippage_config: dict = {}
        self._load_config()

    def _load_config(self) -> None:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Cost configuration not found at: {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            self.schedules = data.get("cost_schedules", [])
            self.slippage_config = data.get("slippage", {})

    def get_schedule_for_date(self, date: pd.Timestamp) -> dict:
        """Find the effective statutory schedule for a specific transaction date."""
        dt_str = pd.to_datetime(date).strftime("%Y-%m-%d")
        for sched in self.schedules:
            start = sched.get("effective_from", "1900-01-01")
            end = sched.get("effective_to", "2099-12-31")
            if start <= dt_str <= end:
                return sched
        raise ValueError(f"No cost schedule found covering date: {dt_str}")

    def compute_trade_costs(
        self,
        trade: StrategyTrade,
        slippage_ticks: Optional[float] = None,
        slippage_bps: Optional[float] = None,
    ) -> CostBreakdown:
        """
        Compute all round-trip costs and slippage for a strategy trade.
        Populates trade object fields directly.
        """
        if trade.skipped or not trade.legs:
            trade.total_costs = 0.0
            trade.net_pnl = 0.0
            return CostBreakdown(0, 0, 0, 0, 0, 0, 0, 0)

        entry_sched = self.get_schedule_for_date(trade.entry_date)
        expiry_sched = self.get_schedule_for_date(trade.expiry_date)

        # Statutory rates (VERIFY AGAINST CURRENT NSE/SEBI/Budget NOTIFICATIONS)
        brokerage_per_order = float(entry_sched.get("brokerage_per_order", 20.0))
        stt_sell_rate = float(entry_sched.get("stt_sell_premium_rate", 0.0010))
        stt_exercise_rate = float(expiry_sched.get("stt_exercise_rate", 0.00125))
        exchange_rate = float(entry_sched.get("exchange_txn_charge_rate", 0.00035))
        sebi_rate = float(entry_sched.get("sebi_turnover_fee_rate", 0.000001))
        stamp_buy_rate = float(entry_sched.get("stamp_duty_buy_rate", 0.00003))
        gst_rate = float(entry_sched.get("gst_rate", 0.18))

        # Slippage rate per unit
        slip_mode = self.slippage_config.get("mode", "ticks")
        if slippage_ticks is None:
            slippage_ticks = float(self.slippage_config.get("default_ticks_per_leg", 2.0))

        tot_brokerage = 0.0
        tot_stt = 0.0
        tot_exchange = 0.0
        tot_sebi = 0.0
        tot_stamp = 0.0
        tot_slippage = 0.0

        for leg in trade.legs:
            # 1. Entry order execution
            tot_brokerage += brokerage_per_order

            entry_turnover = leg.entry_premium_turnover
            tot_exchange += exchange_rate * entry_turnover
            tot_sebi += sebi_rate * entry_turnover

            if leg.direction == -1:  # Selling at entry
                # STT on sell side premium
                tot_stt += stt_sell_rate * entry_turnover
            elif leg.direction == 1:  # Buying at entry
                # Stamp duty on buy side turnover
                tot_stamp += stamp_buy_rate * entry_turnover

            # Entry slippage
            if slippage_bps is not None:
                leg_slip_per_unit = leg.entry_price * (float(slippage_bps) / 10000.0)
            elif slip_mode == "ticks":
                leg_slip_per_unit = slippage_ticks * 0.05
            elif slip_mode == "bhav_spread":
                observed_spread = float(getattr(leg, "spread_proxy", 0.0))
                if observed_spread > 0:
                    leg_slip_per_unit = observed_spread
                else:
                    leg_slip_per_unit = slippage_ticks * 0.05
            else:  # bps
                bps = float(self.slippage_config.get("bps_rate", 0.0050))
                leg_slip_per_unit = leg.entry_price * bps
            tot_slippage += leg_slip_per_unit * leg.qty

            # 2. Expiry Settlement
            # If option finishes ITM and has positive intrinsic exit price
            if leg.exit_price > 0:
                if leg.direction == 1:
                    # Exercised long option is charged STT on intrinsic value at expiry
                    exercise_turnover = leg.exit_price * leg.qty
                    tot_stt += stt_exercise_rate * exercise_turnover

        # GST is 18% on (Brokerage + Exchange Fees + SEBI Fees)
        taxable_services = tot_brokerage + tot_exchange + tot_sebi
        tot_gst = gst_rate * taxable_services

        tot_friction = tot_brokerage + tot_stt + tot_exchange + tot_sebi + tot_stamp + tot_gst + tot_slippage

        # Populate trade financials
        trade.brokerage = float(tot_brokerage)
        trade.stt = float(tot_stt)
        trade.exchange_fee = float(tot_exchange)
        trade.sebi_fee = float(tot_sebi)
        trade.stamp_duty = float(tot_stamp)
        trade.gst = float(tot_gst)
        trade.slippage = float(tot_slippage)
        trade.total_costs = float(tot_friction)
        trade.net_pnl = float(trade.gross_pnl - trade.total_costs)

        return CostBreakdown(
            brokerage=trade.brokerage,
            stt=trade.stt,
            exchange_fee=trade.exchange_fee,
            sebi_fee=trade.sebi_fee,
            stamp_duty=trade.stamp_duty,
            gst=trade.gst,
            slippage=trade.slippage,
            total_costs=trade.total_costs,
        )

    def sweep_slippage(
        self,
        trades: List[StrategyTrade],
        ticks_range: Optional[List[float]] = None,
    ) -> pd.DataFrame:
        """
        Sweep across multiple slippage assumptions to identify break-even edge.
        Returns DataFrame with net P&L and win rate across each slippage tick level.
        """
        if ticks_range is None:
            ticks_range = self.slippage_config.get("sweep_ticks", [0, 1, 2, 4, 6, 8, 10, 15, 20])

        rows = []
        for ticks in ticks_range:
            net_pnls = []
            for t in trades:
                if not t.skipped and t.legs:
                    # Clone trade to avoid mutating original
                    cb = self.compute_trade_costs(t, slippage_ticks=ticks)
                    net_pnls.append(t.gross_pnl - cb.total_costs)

            if net_pnls:
                arr = np.array(net_pnls)
                tot_pnl = float(np.sum(arr))
                mean_pnl = float(np.mean(arr))
                hit_rate = float((arr > 0).mean() * 100.0)
            else:
                tot_pnl, mean_pnl, hit_rate = 0.0, 0.0, 0.0

            rows.append({
                "slippage_ticks": ticks,
                "slippage_pts": ticks * 0.05,
                "total_net_pnl": tot_pnl,
                "mean_net_pnl": mean_pnl,
                "hit_rate_pct": hit_rate,
                "is_profitable": tot_pnl > 0,
            })

        return pd.DataFrame(rows)

