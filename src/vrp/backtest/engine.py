"""Event-Driven Monthly Expiry Backtest Engine."""

import logging
from dataclasses import replace
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from vrp.backtest.metrics import (
    PerformanceTearSheet,
    compute_performance_metrics,
    fixed_capital_returns,
)
from vrp.costs.model import CostModel
from vrp.data.calendar import ExpiryCalendar, ExpiryCycle
from vrp.signals.predict import WalkForwardVrpPredictor, build_signal_features
from vrp.signals.vrp import compute_vrp
from vrp.strategies.base import BaseStrategy, StrategyTrade
from vrp.strategies.condor import IronCondorStrategy
from vrp.strategies.rules import (
    evaluate_always_sell,
    evaluate_filtered,
    evaluate_vix_scaled,
    evaluate_vix_scaled_neutral,
)
from vrp.strategies.sizing import populate_capital_and_returns
from vrp.strategies.straddle import ShortAtmStraddleStrategy

logger = logging.getLogger(__name__)


class BacktestEngine:
    """
    Executes monthly cycle VRP option strategies:
    - Entry ~30 calendar days prior to monthly expiry
    - Exit at monthly expiry settlement
    - Strictly non-overlapping positions
    """

    def __init__(
        self,
        cost_model: CostModel,
        calendar: ExpiryCalendar,
        config: dict,
    ):
        self.cost_model = cost_model
        self.calendar = calendar
        self.config = config

        self.fixed_capital = float(config.get("capital", {}).get("fixed_capital_inr", 5000000.0))
        self.margin_proxy_pct = float(config.get("capital", {}).get("margin_proxy_pct", 0.20))
        self.wing_discount_pct = float(config.get("capital", {}).get("wing_margin_discount_pct", 0.50))
        self.base_lots = int(config.get("capital", {}).get("base_lots", 2))
        self.risk_free_rate = float(config.get("capital", {}).get("risk_free_rate", 0.065))
        self.collateral_yield_rate = float(config.get("capital", {}).get("collateral_yield_rate", 0.065))

    def run_backtest(
        self,
        cash_df: pd.DataFrame,
        vix_df: pd.DataFrame,
        options_df: pd.DataFrame,
        strategy_name: str = "straddle",
        rule_name: str = "always_sell",
        slippage_ticks: Optional[float] = None,
        slippage_bps: Optional[float] = None,
        entry_delay_days: int = 0,
        filter_params: Optional[dict] = None,
        scale_params: Optional[dict] = None,
        cycle_ids: Optional[set[str]] = None,
    ) -> Tuple[pd.DataFrame, PerformanceTearSheet]:
        """
        Execute full historical backtest over all derived monthly expiry cycles.
        """
        # 1. Derive monthly cycles from options data
        trading_calendar = pd.DatetimeIndex(cash_df["date"].unique()).sort_values()
        target_offset = self.config.get("target_entry_offset_days", 30)
        cycles = self.calendar.derive_monthly_cycles(
            bhavcopy_df=options_df,
            trading_calendar=trading_calendar,
            target_offset_days=target_offset,
        )

        # 2. Build pre-trade features & forward target
        features_df = build_signal_features(cash_df, vix_df)
        vrp_target_df = compute_vrp(cash_df, vix_df, calendar_days=30)
        predictor = WalkForwardVrpPredictor(model_type="ridge", alpha=1.0, min_train_samples=36)

        # 3. Instantiate strategy
        strat_cfg = dict(self.config.get("strategies", {}).get(strategy_name, {}))
        strat_cfg["strike_step"] = self.config.get("strike_step", 50)
        strat_cfg["price_field"] = self.config.get("general", {}).get("price_field", "settle_price")
        if "data_mode" in options_df.columns and not options_df.empty:
            strat_cfg["data_mode"] = str(options_df["data_mode"].iloc[0])
        elif options_df.attrs.get("data_mode"):
            strat_cfg["data_mode"] = options_df.attrs["data_mode"]
        mode_key = strat_cfg.get("data_mode", "real_options")
        liq_cfg = self.config.get("liquidity", {}).get(mode_key, {})
        strat_cfg["min_contracts"] = int(liq_cfg.get("min_contracts", strat_cfg.get("min_contracts", 0)))
        strat_cfg["min_open_interest"] = int(liq_cfg.get("min_open_interest", strat_cfg.get("min_open_interest", 0)))

        if strategy_name == "condor":
            strategy: BaseStrategy = IronCondorStrategy(strat_cfg)
        else:
            strategy = ShortAtmStraddleStrategy(strat_cfg)

        cash_lookup = dict(zip(cash_df["date"], cash_df["close"]))
        vix_lookup = dict(zip(vix_df["date"], vix_df["close"]))

        trades: List[StrategyTrade] = []

        for cycle in cycles:
            if cycle_ids is not None and cycle.cycle_id not in cycle_ids:
                continue
            signal_dt = cycle.entry_actual_date
            exp_dt = cycle.expiry_date

            if entry_delay_days > 0:
                matches = np.where(trading_calendar == signal_dt)[0]
                if len(matches) == 0:
                    continue
                fill_idx = int(matches[0]) + entry_delay_days
                if fill_idx >= len(trading_calendar):
                    continue
                entry_dt = pd.Timestamp(trading_calendar[fill_idx])
                if entry_dt >= exp_dt:
                    continue
                exec_cycle = replace(cycle, entry_actual_date=entry_dt)
            else:
                entry_dt = signal_dt
                exec_cycle = cycle

            if signal_dt not in cash_lookup or entry_dt not in cash_lookup or exp_dt not in cash_lookup:
                continue

            spot_entry = cash_lookup[entry_dt]
            spot_expiry = cash_lookup[exp_dt]
            vix_entry = vix_lookup.get(signal_dt, np.nan)

            # Signal lookups at t (signal_dt), even when entry is delayed to t+1
            cur_feat = features_df[features_df["date"] == signal_dt]
            vix_zscore = (
                float(cur_feat["vix_zscore"].iloc[0])
                if not cur_feat.empty and not pd.isna(cur_feat["vix_zscore"].iloc[0])
                else np.nan
            )

            # Predict forward VRP using strictly completed historical windows
            predicted_vrp = predictor.predict_at_date(features_df, vrp_target_df, signal_dt, calendar_lag_days=30)

            # 4. Evaluate Rule
            if rule_name == "always_sell":
                decision = evaluate_always_sell(base_lots=self.base_lots)
            elif rule_name == "filtered":
                fp = filter_params or self.config.get("rules", {}).get("filtered", {})
                decision = evaluate_filtered(
                    vix_zscore=vix_zscore,
                    predicted_vrp=predicted_vrp,
                    zscore_threshold=fp.get("zscore_min", 0.5),
                    predicted_vrp_threshold=fp.get("pred_vrp_min", 0.002),
                    condition=fp.get("condition", "or"),
                    base_lots=self.base_lots,
                )
            elif rule_name == "vix_scaled":
                sp = scale_params or self.config.get("rules", {}).get("vix_scaled", {})
                decision = evaluate_vix_scaled(
                    vix_level=vix_entry,
                    base_lots=int(sp.get("base_lots", self.base_lots)),
                    vix_anchor=sp.get("vix_scale_anchor", 15.0),
                    min_scale=sp.get("min_scale", 0.5),
                    max_scale=sp.get("max_scale", 2.0),
                )
            elif rule_name == "vix_scaled_neutral":
                sp = scale_params or self.config.get("rules", {}).get("vix_scaled_neutral", {})
                decision = evaluate_vix_scaled_neutral(
                    vix_level=vix_entry,
                    base_lots=int(sp.get("base_lots", self.base_lots)),
                    vix_anchor=sp.get("vix_scale_anchor", 15.0),
                    min_scale=sp.get("min_scale", 0.5),
                    max_scale=sp.get("max_scale", 1.5),
                )
            else:
                raise ValueError(f"Unknown rule: {rule_name}")

            if not decision.should_trade:
                # Trade skipped by signal rule
                empty_trade = StrategyTrade(
                    cycle_id=cycle.cycle_id,
                    strategy_name=strategy_name,
                    rule_name=rule_name,
                    entry_date=entry_dt,
                    expiry_date=exp_dt,
                    spot_entry=spot_entry,
                    spot_expiry=spot_expiry,
                    vix_entry=vix_entry,
                    vix_zscore=vix_zscore,
                    predicted_vrp=predicted_vrp,
                    num_lots=0,
                    lot_size=cycle.lot_size,
                    total_qty=0,
                    skipped=True,
                    skip_reason=decision.reason,
                )
                populate_capital_and_returns(
                    empty_trade,
                    fixed_capital=self.fixed_capital,
                    margin_proxy_pct=self.margin_proxy_pct,
                    wing_discount_pct=self.wing_discount_pct,
                )
                trades.append(empty_trade)
                continue

            # 5. Construct Trade
            trade = strategy.construct_trade(
                cycle=exec_cycle,
                bhavcopy_df=options_df,
                spot_entry=spot_entry,
                spot_expiry=spot_expiry,
                vix_entry=vix_entry,
                vix_zscore=vix_zscore,
                predicted_vrp=predicted_vrp,
                num_lots=decision.num_lots,
                rule_name=rule_name,
            )

            # 6. Apply Cost Model
            self.cost_model.compute_trade_costs(
                trade, slippage_ticks=slippage_ticks, slippage_bps=slippage_bps
            )

            # 7. Sizing & Return Attribution
            populate_capital_and_returns(
                trade,
                fixed_capital=self.fixed_capital,
                margin_proxy_pct=self.margin_proxy_pct,
                wing_discount_pct=self.wing_discount_pct,
            )
            trade.is_synthetic = bool(options_df.attrs.get("is_synthetic", False))
            trades.append(trade)

        # 8. Convert to DataFrame
        trade_rows = []
        for t in trades:
            trade_rows.append({
                "cycle_id": t.cycle_id,
                "strategy_name": t.strategy_name,
                "rule_name": t.rule_name,
                "entry_date": t.entry_date,
                "expiry_date": t.expiry_date,
                "spot_entry": t.spot_entry,
                "spot_expiry": t.spot_expiry,
                "vix_entry": t.vix_entry,
                "vix_zscore": t.vix_zscore,
                "predicted_vrp": t.predicted_vrp,
                "num_lots": t.num_lots,
                "lot_size": t.lot_size,
                "total_qty": t.total_qty,
                "gross_entry_cash": t.gross_entry_cash,
                "gross_exit_cash": t.gross_exit_cash,
                "gross_pnl": t.gross_pnl,
                "brokerage": t.brokerage,
                "stt": t.stt,
                "exchange_fee": t.exchange_fee,
                "sebi_fee": t.sebi_fee,
                "stamp_duty": t.stamp_duty,
                "gst": t.gst,
                "slippage": t.slippage,
                "total_costs": t.total_costs,
                "net_pnl": t.net_pnl,
                "margin_required": t.margin_required,
                "fixed_capital": t.fixed_capital,
                "return_on_margin": t.return_on_margin,
                "return_on_capital": t.return_on_capital,
                "skipped": t.skipped,
                "skip_reason": t.skip_reason,
                "is_synthetic": t.is_synthetic,
            })

        trade_df = pd.DataFrame(trade_rows)
        if not trade_df.empty:
            trade_df["gross_return_on_capital"] = fixed_capital_returns(
                trade_df["gross_pnl"], self.fixed_capital
            )

        # 9. Performance metrics include skipped cycles as zero-return periods.
        if not trade_df.empty:
            tear_sheet = compute_performance_metrics(
                returns_series=trade_df["return_on_capital"],
                pnl_series=trade_df["net_pnl"],
                gross_pnl_series=trade_df["gross_pnl"],
                costs_series=trade_df["total_costs"],
                trade_meta=trade_df,
                risk_free_rate=self.risk_free_rate,
                cash_yield_rate=self.collateral_yield_rate,
            )
            tear_sheet.total_trades = len(trade_df)
            tear_sheet.executed_trades = int((~trade_df["skipped"]).sum())
            tear_sheet.skipped_trades = int(trade_df["skipped"].sum())
        else:
            tear_sheet = compute_performance_metrics([])

        return trade_df, tear_sheet

