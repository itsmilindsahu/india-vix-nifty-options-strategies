"""Expanding Window Walk-Forward Optimization and Out-of-Sample Evaluation."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from vrp.backtest.engine import BacktestEngine
from vrp.backtest.metrics import PerformanceTearSheet, compute_performance_metrics

DEFAULT_PARAM_GRID = [
    {"zscore_min": 0.0, "pred_vrp_min": 0.0},
    {"zscore_min": 0.25, "pred_vrp_min": 0.001},
    {"zscore_min": 0.5, "pred_vrp_min": 0.002},
    {"zscore_min": 0.75, "pred_vrp_min": 0.003},
    {"zscore_min": 1.0, "pred_vrp_min": 0.005},
]


@dataclass
class WalkForwardFoldResult:
    """Artifact of a single expanding window walk-forward fold."""
    fold_id: int
    train_start_cycle: str
    train_end_cycle: str
    test_start_cycle: str
    test_end_cycle: str
    chosen_params: dict
    in_sample_sharpe: float
    out_of_sample_sharpe: float
    num_train_cycles: int
    num_test_cycles: int


class WalkForwardOptimizer:
    """
    Executes expanding-window walk-forward parameter selection and out-of-sample testing.
    Strictly forbids test-period data from leaking into the training set.
    """

    def __init__(
        self,
        engine: BacktestEngine,
        min_train_cycles: int = 36,
        step_cycles: int = 12,
    ):
        self.engine = engine
        self.min_train_cycles = min_train_cycles
        self.step_cycles = step_cycles

    def run_walkforward(
        self,
        cash_df: pd.DataFrame,
        vix_df: pd.DataFrame,
        options_df: pd.DataFrame,
        strategy_name: str = "straddle",
        rule_name: str = "filtered",
        param_grid: Optional[List[dict]] = None,
        cycle_ids: Optional[set[str]] = None,
    ) -> Tuple[pd.DataFrame, List[WalkForwardFoldResult], PerformanceTearSheet]:
        """
        Run expanding-window walk-forward across cycles.
        """
        # Derive all available cycles
        trading_calendar = pd.DatetimeIndex(cash_df["date"].unique()).sort_values()
        all_cycles = self.engine.calendar.derive_monthly_cycles(
            bhavcopy_df=options_df,
            trading_calendar=trading_calendar,
            target_offset_days=self.engine.config.get("target_entry_offset_days", 30),
        )
        if cycle_ids is not None:
            all_cycles = [cycle for cycle in all_cycles if cycle.cycle_id in cycle_ids]

        n_cycles = len(all_cycles)
        if n_cycles < self.min_train_cycles + 1:
            raise ValueError(
                f"Total available cycles ({n_cycles}) is insufficient for min_train_cycles ({self.min_train_cycles})."
            )

        # Default parameter grid for filtered rule
        if param_grid is None:
            param_grid = DEFAULT_PARAM_GRID

        fold_results: List[WalkForwardFoldResult] = []
        out_of_sample_trades: List[pd.DataFrame] = []

        fold_idx = 0
        test_start_idx = self.min_train_cycles

        while test_start_idx < n_cycles:
            test_end_idx = min(test_start_idx + self.step_cycles, n_cycles)
            test_cycles = all_cycles[test_start_idx:test_end_idx]
            train_cycles = [
                cycle
                for cycle in all_cycles[:test_start_idx]
                if cycle.expiry_date < test_cycles[0].entry_actual_date
            ]
            if len(train_cycles) < self.min_train_cycles:
                test_start_idx += 1
                continue

            # In-sample Grid Search on train_cycles ONLY
            best_sharpe = -999.0
            best_params = param_grid[0]

            train_cycle_ids = {cycle.cycle_id for cycle in train_cycles}

            for params in param_grid:
                _, in_sample_ts = self.engine.run_backtest(
                    cash_df=cash_df,
                    vix_df=vix_df,
                    options_df=options_df,
                    strategy_name=strategy_name,
                    rule_name=rule_name,
                    filter_params=params,
                    cycle_ids=train_cycle_ids,
                )
                if in_sample_ts.sharpe_ratio > best_sharpe:
                    best_sharpe = in_sample_ts.sharpe_ratio
                    best_params = params

            # Out-of-sample execution on test_cycles with chosen best_params
            oos_trade_df, oos_ts = self.engine.run_backtest(
                cash_df=cash_df,
                vix_df=vix_df,
                options_df=options_df,
                strategy_name=strategy_name,
                rule_name=rule_name,
                filter_params=best_params,
                cycle_ids={cycle.cycle_id for cycle in test_cycles},
            )
            oos_trade_df["walk_forward_fold"] = fold_idx
            out_of_sample_trades.append(oos_trade_df)

            fold_res = WalkForwardFoldResult(
                fold_id=fold_idx,
                train_start_cycle=train_cycles[0].cycle_id,
                train_end_cycle=train_cycles[-1].cycle_id,
                test_start_cycle=test_cycles[0].cycle_id,
                test_end_cycle=test_cycles[-1].cycle_id,
                chosen_params=best_params,
                in_sample_sharpe=best_sharpe,
                out_of_sample_sharpe=oos_ts.sharpe_ratio,
                num_train_cycles=len(train_cycles),
                num_test_cycles=len(test_cycles),
            )
            fold_results.append(fold_res)

            # Advance expanding window
            fold_idx += 1
            test_start_idx = test_end_idx

        if not fold_results:
            raise ValueError(
                "No walk-forward folds had enough fully matured training cycles before the test entry."
            )

        # Combine all out-of-sample trades
        all_oos_df = pd.concat(out_of_sample_trades, ignore_index=True) if out_of_sample_trades else pd.DataFrame()

        # Compute aggregate out-of-sample performance metrics
        if not all_oos_df.empty:
            total_ts = compute_performance_metrics(
                returns_series=all_oos_df["return_on_capital"],
                pnl_series=all_oos_df["net_pnl"],
                gross_pnl_series=all_oos_df["gross_pnl"],
                costs_series=all_oos_df["total_costs"],
                trade_meta=all_oos_df,
            )
            total_ts.total_trades = len(all_oos_df)
            total_ts.executed_trades = int((~all_oos_df["skipped"]).sum())
            total_ts.skipped_trades = int(all_oos_df["skipped"].sum())
        else:
            total_ts = compute_performance_metrics([])

        return all_oos_df, fold_results, total_ts

    def select_parameters(
        self,
        cash_df: pd.DataFrame,
        vix_df: pd.DataFrame,
        options_df: pd.DataFrame,
        cycle_ids: set[str],
        strategy_name: str = "straddle",
        rule_name: str = "filtered",
        param_grid: Optional[List[dict]] = None,
    ) -> Tuple[dict, float]:
        """Select thresholds using only the explicitly supplied development cycle IDs."""
        if not cycle_ids:
            raise ValueError("cycle_ids must include development cycles for threshold selection")
        candidates = param_grid or DEFAULT_PARAM_GRID
        best_params = candidates[0]
        best_sharpe = -np.inf
        for params in candidates:
            _, metrics = self.engine.run_backtest(
                cash_df=cash_df,
                vix_df=vix_df,
                options_df=options_df,
                strategy_name=strategy_name,
                rule_name=rule_name,
                filter_params=params,
                cycle_ids=cycle_ids,
            )
            if metrics.sharpe_ratio > best_sharpe:
                best_params = params
                best_sharpe = metrics.sharpe_ratio
        return best_params, float(best_sharpe)

