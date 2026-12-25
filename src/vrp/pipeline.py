"""End-to-End Pipeline: Generates/loads data, executes backtests, statistical inference, and reports."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import yaml

from vrp.backtest.engine import BacktestEngine
from vrp.backtest.metrics import compute_performance_metrics
from vrp.backtest.walkforward import WalkForwardOptimizer
from vrp.costs.model import CostModel
from vrp.data.calendar import ExpiryCalendar
from vrp.data.download import MarketDataDownloadError, download_market_data
from vrp.data.loaders import load_india_vix, load_nifty_cash
from vrp.data.modes import get_data_mode_label
from vrp.data.simulated_options import generate_simulated_option_chain
from vrp.data.synthetic import generate_synthetic_market_data
from vrp.reports.figures import (
    plot_drawdowns,
    plot_equity_curves,
    plot_regime_bars,
    plot_strategy_comparison,
    plot_strategy_cost_curves,
    plot_vrp_distribution,
    plot_variance_comparison,
    plot_vix_regimes,
    plot_vrp_timeseries,
    plot_walkforward_sharpe,
)
from vrp.reports.tables import build_comparison_row, compute_regime_table, save_tables_to_disk
from vrp.signals.predict import build_signal_features
from vrp.signals.vrp import compute_vrp, summarize_vrp_distribution
from vrp.stats.bootstrap import bootstrap_sharpe_and_pnl_ci
from vrp.stats.deflated_sharpe import EvaluationCounter, deflated_sharpe_ratio
from vrp.stats.hac import run_mincer_zarnowitz_regression
from vrp.stats.spa import run_hansen_spa

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _repo_path(path: str | Path | None, default: str) -> Path:
    resolved = Path(path) if path is not None else Path(default)
    return resolved if resolved.is_absolute() else REPO_ROOT / resolved


def compute_config_hash(config_paths: list) -> str:
    """Compute sha256 hash of configuration files for provenance tracking."""
    hasher = hashlib.sha256()
    for p in config_paths:
        path = Path(p)
        if path.exists():
            hasher.update(path.read_bytes())
    return hasher.hexdigest()[:16]


def _resolve_evaluation_window_sizes(
    total_cycles: int,
    requested_held_out_cycles: int,
    configured_min_train_cycles: int,
    step_cycles: int,
) -> Tuple[int, int]:
    """Keep configured windows for long histories; scale them for short samples."""
    if min(total_cycles, requested_held_out_cycles, configured_min_train_cycles, step_cycles) < 1:
        raise ValueError("Cycle counts and walk-forward window sizes must be positive.")
    if total_cycles < 2:
        raise ValueError("At least two complete cycles are needed for development and holdout.")

    held_out_cycles = min(requested_held_out_cycles, total_cycles - 1)
    min_train_cycles = configured_min_train_cycles
    reserve = step_cycles + 4
    if total_cycles < min_train_cycles + held_out_cycles + reserve:
        min_train_cycles = min(
            configured_min_train_cycles,
            max(12, total_cycles - held_out_cycles - reserve),
        )
        if total_cycles < min_train_cycles + held_out_cycles + reserve:
            held_out_cycles = min(requested_held_out_cycles, max(1, total_cycles // 5))
            min_train_cycles = min(
                configured_min_train_cycles,
                max(12, total_cycles - held_out_cycles - reserve),
            )

    if total_cycles < min_train_cycles + held_out_cycles + reserve:
        raise ValueError(
            f"{total_cycles} complete cycles are insufficient for a held-out evaluation "
            f"with at least 12 training cycles and a {step_cycles}-cycle walk-forward step."
        )
    return held_out_cycles, min_train_cycles


def run_full_pipeline(
    config_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    force_synthetic: bool = False,
    data_mode_override: str | None = None,
    frozen_filter_params: dict | None = None,
    options_start_date: str | None = None,
    expiry_start_date: str | None = None,
    fixed_window_report: bool = False,
) -> dict:
    """Run full reproducible backtesting, statistical validation, and reporting pipeline."""
    cfg_dir = _repo_path(config_dir, "config")
    rep_path = _repo_path(reports_dir, "reports")
    proc_path = _repo_path(processed_dir, "data/processed")
    data_cfg_path = cfg_dir / "data.yaml"
    costs_cfg_path = cfg_dir / "costs.yaml"
    strat_cfg_path = cfg_dir / "strategy.yaml"

    with open(strat_cfg_path, "r", encoding="utf-8") as f:
        strat_cfg = yaml.safe_load(f)
    with open(data_cfg_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    config_hash = compute_config_hash([data_cfg_path, costs_cfg_path, strat_cfg_path])
    logger.info("Starting pipeline execution with config hash: %s", config_hash)

    configured_mode = "synthetic" if force_synthetic else (
        data_mode_override or data_cfg.get("data_mode", "simulated_bs")
    )
    get_data_mode_label(configured_mode)
    data_paths = data_cfg.get("data_paths", {})
    raw_dir = _repo_path(data_paths.get("raw_dir"), "data/raw")
    raw_vix_path = _repo_path(data_paths.get("vix_raw"), "data/raw/vix_daily.csv")
    raw_nifty_path = _repo_path(data_paths.get("nifty_cash_raw"), "data/raw/nifty50_daily.csv")
    sample_dir = REPO_ROOT / "data" / "sample"
    source_data_rows = None

    if configured_mode == "synthetic":
        cash_df, vix_df, options_df = generate_synthetic_market_data(
            start_date="2018-01-01",
            end_date="2024-12-31",
            seed=strat_cfg.get("general", {}).get("random_seed", 42),
            num_strikes_each_side=15,
        )
        data_mode = "synthetic"
        data_source = "calibrated Heston simulation"
    else:
        if not (raw_vix_path.exists() and raw_nifty_path.exists()):
            try:
                download_market_data(raw_dir=raw_dir, sample_dir=sample_dir)
            except MarketDataDownloadError as exc:
                logger.error(
                    "Real market data download failed: %s. Provide manual CSVs at %s and %s; "
                    "the pipeline will try those files, then bundled samples, then SYNTHETIC mode.",
                    exc,
                    raw_vix_path,
                    raw_nifty_path,
                )

        source_paths = (raw_vix_path, raw_nifty_path)
        if all(path.exists() for path in source_paths):
            vix_df = load_india_vix(raw_vix_path)
            cash_df = load_nifty_cash(raw_nifty_path)
            data_source = "data/raw manual or downloaded CSVs"
        else:
            sample_vix_path = sample_dir / "vix_daily.csv"
            sample_nifty_path = sample_dir / "nifty50_daily.csv"
            if sample_vix_path.exists() and sample_nifty_path.exists():
                logger.warning("Using bundled real market-data samples from data/sample/.")
                vix_df = load_india_vix(sample_vix_path)
                cash_df = load_nifty_cash(sample_nifty_path)
                data_source = "bundled real data/sample CSVs"
            else:
                logger.warning("No complete real VIX/Nifty pair is available; falling back to SYNTHETIC mode.")
                cash_df, vix_df, options_df = generate_synthetic_market_data(
                    start_date="2018-01-01",
                    end_date="2024-12-31",
                    seed=strat_cfg.get("general", {}).get("random_seed", 42),
                    num_strikes_each_side=15,
                )
                configured_mode = "synthetic"
                data_mode = "synthetic"
                data_source = "calibrated Heston simulation after unavailable real data"

        if configured_mode != "synthetic":
            source_data_rows = {"vix": len(vix_df), "nifty": len(cash_df)}
            common_dates = pd.Index(cash_df["date"]).intersection(pd.Index(vix_df["date"]))
            cash_df = cash_df[cash_df["date"].isin(common_dates)].reset_index(drop=True)
            vix_df = vix_df[vix_df["date"].isin(common_dates)].reset_index(drop=True)
            if cash_df.empty:
                raise ValueError("Real VIX and Nifty files contain no common trading dates.")

            if configured_mode == "real_options":
                from vrp.data.bhavcopy import load_bhavcopy_file

                bhav_dir = raw_dir / "bhavcopy"
                bhav_files = list(bhav_dir.rglob("*.csv")) + list(bhav_dir.rglob("*.zip"))
                bhav_files += list(raw_dir.glob("fo*.csv")) + list(raw_dir.glob("fo*.zip"))
                if not bhav_files:
                    raise FileNotFoundError(
                        "data_mode is real_options but no NSE bhavcopy files were found. "
                        "Place bhavcopy CSV/ZIP files in data/raw/bhavcopy/."
                    )
                unique_bhav_files = sorted(set(bhav_files))
                bhav_dfs = [load_bhavcopy_file(path) for path in unique_bhav_files]
                options_df = pd.concat(bhav_dfs, ignore_index=True)
                if options_df.empty:
                    raise ValueError("NSE bhavcopy files were found but contained no usable option quotes.")
                futures_dfs = [
                    load_bhavcopy_file(path, instrument_filter="FUTIDX")
                    for path in unique_bhav_files
                ]
                futures_df = pd.concat(futures_dfs, ignore_index=True)
                options_df.attrs["nifty_future_expiries"] = (
                    pd.to_datetime(futures_df["expiry"])
                    .dropna()
                    .dt.strftime("%Y-%m-%d")
                    .drop_duplicates()
                    .tolist()
                )
                data_mode = "real_options"
                data_source += " plus NSE bhavcopy"
            else:
                options_df = generate_simulated_option_chain(
                    cash_df,
                    vix_df,
                    strike_step=int(data_cfg.get("strike_step", 50)),
                )
                if options_start_date is not None:
                    options_df = options_df[
                        pd.to_datetime(options_df["date"]) >= pd.Timestamp(options_start_date)
                    ].reset_index(drop=True)
                data_mode = "simulated_bs"
                data_source += " plus Black-Scholes simulated premiums"

    if expiry_start_date is not None and not options_df.empty:
        options_df = options_df[
            pd.to_datetime(options_df["expiry"]) >= pd.Timestamp(expiry_start_date)
        ].reset_index(drop=True)

    is_synthetic = data_mode == "synthetic"
    mode_label = get_data_mode_label(data_mode)
    logger.info("Pipeline data mode: %s | %s", data_mode, mode_label)

    for frame in (cash_df, vix_df, options_df):
        frame["data_mode"] = data_mode
        frame["data_mode_label"] = mode_label

    # Save to processed directory
    proc_path.mkdir(parents=True, exist_ok=True)
    cash_df.to_parquet(proc_path / "cash.parquet", index=False)
    vix_df.to_parquet(proc_path / "vix.parquet", index=False)
    options_df.to_parquet(proc_path / "options.parquet", index=False)

    # 2. VRP Signal Analysis & HAC Mincer-Zarnowitz Regression
    vrp_df = compute_vrp(cash_df, vix_df, calendar_days=30, demean=False)
    vrp_stats = summarize_vrp_distribution(vrp_df)
    hac_res = run_mincer_zarnowitz_regression(vrp_df, hac_lags=30)

    # 3. Initialize Engine
    cost_model = CostModel(costs_cfg_path)
    calendar = ExpiryCalendar(data_cfg_path)
    engine = BacktestEngine(cost_model, calendar, strat_cfg)

    # 4. Run Backtests across Rules for Straddle
    rules = ["always_sell", "filtered", "vix_scaled"]
    trades_dict = {}
    metrics_dict = {}

    for rule in rules:
        df_trades, ts = engine.run_backtest(
            cash_df=cash_df,
            vix_df=vix_df,
            options_df=options_df,
            strategy_name="straddle",
            rule_name=rule,
            filter_params=(frozen_filter_params if rule == "filtered" else None),
        )
        trades_dict[rule] = df_trades
        metrics_dict[rule] = ts
        # Record into global counter
        EvaluationCounter.record_evaluation(ts.sharpe_ratio)

    # Also run Condor strategy for comparison
    condor_trades, condor_ts = engine.run_backtest(
        cash_df=cash_df,
        vix_df=vix_df,
        options_df=options_df,
        strategy_name="condor",
        rule_name="always_sell",
    )
    EvaluationCounter.record_evaluation(condor_ts.sharpe_ratio)

    # 5. Walk-Forward Expanding Window Optimization
    all_cycles = calendar.derive_monthly_cycles(
        bhavcopy_df=options_df,
        trading_calendar=pd.DatetimeIndex(cash_df["date"].unique()).sort_values(),
        target_offset_days=strat_cfg.get("target_entry_offset_days", 30),
    )
    if not all_cycles:
        raise ValueError("No complete monthly option cycles are available for the held-out evaluation.")
    walk_forward_cfg = strat_cfg.get("walk_forward", {})
    requested_held_out_months = int(walk_forward_cfg.get("held_out_months", 24))
    configured_min_train_cycles = int(walk_forward_cfg.get("min_train_months", 36))
    walk_forward_step_cycles = int(walk_forward_cfg.get("step_months", 12))
    if requested_held_out_months < 1:
        raise ValueError("walk_forward.held_out_months must be at least one.")
    if fixed_window_report:
        held_out_months, min_train_cycles = len(all_cycles), 0
    else:
        held_out_months, min_train_cycles = _resolve_evaluation_window_sizes(
            total_cycles=len(all_cycles),
            requested_held_out_cycles=requested_held_out_months,
            configured_min_train_cycles=configured_min_train_cycles,
            step_cycles=walk_forward_step_cycles,
        )
    if held_out_months != requested_held_out_months or min_train_cycles != configured_min_train_cycles:
        logger.warning(
            "Short history: using %d held-out cycles and %d minimum training cycles "
            "(configured: %d and %d).",
            held_out_months,
            min_train_cycles,
            requested_held_out_months,
            configured_min_train_cycles,
        )
    wf_optimizer = None if fixed_window_report else WalkForwardOptimizer(
        engine, min_train_cycles=min_train_cycles, step_cycles=walk_forward_step_cycles
    )
    held_out_cycles = all_cycles[-held_out_months:]
    if not held_out_cycles:
        raise ValueError("The configured held-out period contains no complete monthly cycles.")
    first_held_out_entry = min(cycle.entry_actual_date for cycle in held_out_cycles)
    development_cycles = [] if fixed_window_report else [
        cycle for cycle in all_cycles if cycle.expiry_date < first_held_out_entry
    ]
    if (not fixed_window_report and len(development_cycles) < min_train_cycles + 1) or not held_out_cycles:
        raise ValueError(
            "The held-out split requires at least one more development cycle than the "
            f"minimum training window ({min_train_cycles}) and one held-out cycle; "
            f"found {len(development_cycles)} and {len(held_out_cycles)}."
        )
    development_cycle_ids = {cycle.cycle_id for cycle in development_cycles}
    held_out_cycle_ids = {cycle.cycle_id for cycle in held_out_cycles}
    if fixed_window_report:
        selected_filter_params = frozen_filter_params or strat_cfg.get("rules", {}).get("filtered", {})
        selected_development_sharpe = 0.0
        development_trades = pd.DataFrame()
        development_ts = compute_performance_metrics(pd.Series(dtype=float))
    else:
        selected_filter_params, selected_development_sharpe = wf_optimizer.select_parameters(
            cash_df=cash_df,
            vix_df=vix_df,
            options_df=options_df,
            cycle_ids=development_cycle_ids,
            strategy_name="straddle",
            rule_name="filtered",
        )
        development_trades, development_ts = engine.run_backtest(
            cash_df=cash_df,
            vix_df=vix_df,
            options_df=options_df,
            strategy_name="straddle",
            rule_name="filtered",
            filter_params=selected_filter_params,
            cycle_ids=development_cycle_ids,
        )
    held_out_trades, held_out_ts = engine.run_backtest(
        cash_df=cash_df,
        vix_df=vix_df,
        options_df=options_df,
        strategy_name="straddle",
        rule_name="filtered",
        filter_params=selected_filter_params,
        cycle_ids=held_out_cycle_ids,
    )
    held_out_always_sell, _ = engine.run_backtest(
        cash_df=cash_df,
        vix_df=vix_df,
        options_df=options_df,
        strategy_name="straddle",
        rule_name="always_sell",
        cycle_ids=held_out_cycle_ids,
    )
    held_out_vix_scaled, _ = engine.run_backtest(
        cash_df=cash_df,
        vix_df=vix_df,
        options_df=options_df,
        strategy_name="straddle",
        rule_name="vix_scaled",
        cycle_ids=held_out_cycle_ids,
    )
    held_out_condor, _ = engine.run_backtest(
        cash_df=cash_df,
        vix_df=vix_df,
        options_df=options_df,
        strategy_name="condor",
        rule_name="always_sell",
        cycle_ids=held_out_cycle_ids,
    )
    if fixed_window_report:
        wf_trades, wf_folds, wf_ts = pd.DataFrame(), [], compute_performance_metrics(pd.Series(dtype=float))
    else:
        wf_trades, wf_folds, wf_ts = wf_optimizer.run_walkforward(
            cash_df=cash_df,
            vix_df=vix_df,
            options_df=options_df,
            strategy_name="straddle",
            rule_name="filtered",
            cycle_ids=development_cycle_ids,
        )

    # 6. Statistical Significance & Multiple Testing
    # Hansen SPA: Benchmark 1 = always_sell
    bench_returns = trades_dict["always_sell"]["return_on_capital"].fillna(0.0)
    cand_returns = {
        "filtered": trades_dict["filtered"]["return_on_capital"].fillna(0.0),
        "vix_scaled": trades_dict["vix_scaled"]["return_on_capital"].fillna(0.0),
        "condor": condor_trades["return_on_capital"].fillna(0.0),
    }
    spa_vs_always_sell = run_hansen_spa(bench_returns, cand_returns, reps=1000, block_size=3)

    # Hansen SPA: Benchmark 2 = cash (0% excess return)
    cash_returns = np.zeros(len(bench_returns))
    cand_with_always = {**cand_returns, "always_sell": bench_returns}
    spa_vs_cash = run_hansen_spa(cash_returns, cand_with_always, reps=1000, block_size=3)

    # Deflated Sharpe Ratio
    best_sharpe = max(ts.sharpe_ratio for ts in metrics_dict.values())
    dsr_val, exp_max_sr = deflated_sharpe_ratio(
        observed_sr=best_sharpe,
        n_samples=len(bench_returns),
    )

    # Stationary Bootstrap CIs for always_sell and filtered
    boot_always = bootstrap_sharpe_and_pnl_ci(
        trades_dict["always_sell"]["return_on_capital"].fillna(0.0),
        trades_dict["always_sell"]["net_pnl"].fillna(0.0),
        reps=1000,
        expected_block_size=3,
    )
    boot_filtered = bootstrap_sharpe_and_pnl_ci(
        trades_dict["filtered"]["return_on_capital"].fillna(0.0),
        trades_dict["filtered"]["net_pnl"].fillna(0.0),
        reps=1000,
        expected_block_size=3,
    )

    # 7. Slippage Sweep (wide tick range + percentage-of-premium bps cases)
    sweep_ticks = cost_model.slippage_config.get("sweep_ticks", [0, 2, 4, 10, 20, 40, 100])
    sweep_bps = cost_model.slippage_config.get("sweep_bps", [25, 50, 100, 200])
    sweep_results = []
    for ticks in sweep_ticks:
        t_df, t_ts = engine.run_backtest(
            cash_df, vix_df, options_df, strategy_name="straddle", rule_name="always_sell", slippage_ticks=ticks
        )
        sweep_results.append({
            "Slippage Model": "ticks",
            "Slippage Level": f"{ticks} ticks",
            "Slippage (INR pts)": round(ticks * 0.05, 4),
            "Net Return (%)": round(t_ts.total_return * 100.0, 2),
            "Ann. Net Return (%)": round(t_ts.annualized_return * 100.0, 2),
            "Net Sharpe": round(t_ts.sharpe_ratio, 2),
            "Max DD (%)": round(t_ts.max_drawdown * 100.0, 2),
            "Total Net PnL (INR)": round(t_ts.total_net_pnl, 2),
            "Edge Retained": bool(t_ts.total_net_pnl > 0),
        })
    for bps in sweep_bps:
        t_df, t_ts = engine.run_backtest(
            cash_df, vix_df, options_df, strategy_name="straddle", rule_name="always_sell", slippage_bps=bps
        )
        sweep_results.append({
            "Slippage Model": "pct_of_premium",
            "Slippage Level": f"{bps} bps ({bps / 100.0:.2f}%)",
            "Slippage (INR pts)": None,
            "Net Return (%)": round(t_ts.total_return * 100.0, 2),
            "Ann. Net Return (%)": round(t_ts.annualized_return * 100.0, 2),
            "Net Sharpe": round(t_ts.sharpe_ratio, 2),
            "Max DD (%)": round(t_ts.max_drawdown * 100.0, 2),
            "Total Net PnL (INR)": round(t_ts.total_net_pnl, 2),
            "Edge Retained": bool(t_ts.total_net_pnl > 0),
        })
    sweep_df = pd.DataFrame(sweep_results)

    # 7b. Execution Timing Comparison (signal at t, enter at t vs t+1)
    timing_rows = []
    timing_specs = [
        ("Straddle (always_sell)", "straddle", "always_sell", held_out_always_sell, None),
        ("Straddle (filtered)", "straddle", "filtered", held_out_trades, selected_filter_params),
        ("Straddle (vix_scaled)", "straddle", "vix_scaled", held_out_vix_scaled, None),
        ("Iron Condor (always_sell)", "condor", "always_sell", held_out_condor, None),
    ]
    for label, s_name, r_name, t0_df, f_params in timing_specs:
        t0_row = build_comparison_row(f"{label} [signal t, fill t]", t0_df, fixed_capital=engine.fixed_capital)
        t0_row["Execution Timing"] = "t (same-day settlement)"
        timing_rows.append(t0_row)
        t1_df, _ = engine.run_backtest(
            cash_df=cash_df,
            vix_df=vix_df,
            options_df=options_df,
            strategy_name=s_name,
            rule_name=r_name,
            entry_delay_days=1,
            filter_params=f_params,
            cycle_ids=held_out_cycle_ids,
        )
        t1_row = build_comparison_row(f"{label} [signal t, fill t+1]", t1_df, fixed_capital=engine.fixed_capital)
        t1_row["Execution Timing"] = "t+1 (next-day settlement)"
        timing_rows.append(t1_row)
    timing_comp_df = pd.DataFrame(timing_rows)

    # 8. Regime Breakdown Table
    regime_df = compute_regime_table(trades_dict["always_sell"], strat_cfg.get("regimes", {}))

    # Strategy comparison table reports gross and net fixed-capital metrics.
    strat_comp_rows = []
    for r in rules:
        strat_comp_rows.append(
            build_comparison_row(
                f"Straddle ({r})",
                trades_dict[r],
                fixed_capital=engine.fixed_capital,
            )
        )
    strat_comp_rows.extend([
        build_comparison_row(
            "Iron Condor (always_sell)",
            condor_trades,
            fixed_capital=engine.fixed_capital,
        ),
        build_comparison_row(
            "Straddle (Walk-Forward OOS, development)",
            wf_trades,
            fixed_capital=engine.fixed_capital,
        ),
        build_comparison_row(
            "Straddle (selected thresholds, development)",
            development_trades,
            fixed_capital=engine.fixed_capital,
        ),
        build_comparison_row(
            "Straddle (final held-out OOS)",
            held_out_trades,
            fixed_capital=engine.fixed_capital,
        ),
    ])
    strat_comp_df = pd.DataFrame(strat_comp_rows)
    held_out_comp_df = pd.DataFrame([
        build_comparison_row(
            "Straddle (always_sell, final held-out OOS)",
            held_out_always_sell,
            fixed_capital=engine.fixed_capital,
        ),
        build_comparison_row(
            "Straddle (filtered, selected thresholds; final held-out OOS)",
            held_out_trades,
            fixed_capital=engine.fixed_capital,
        ),
        build_comparison_row(
            "Straddle (vix_scaled, final held-out OOS)",
            held_out_vix_scaled,
            fixed_capital=engine.fixed_capital,
        ),
        build_comparison_row(
            "Iron Condor (always_sell, final held-out OOS)",
            held_out_condor,
            fixed_capital=engine.fixed_capital,
        ),
        build_comparison_row(
            "Cash (0% return benchmark)",
            pd.DataFrame(),
            fixed_capital=engine.fixed_capital,
        ),
    ])

    # 9. Walk-Forward Fold Table
    wf_fold_rows = []
    for f in wf_folds:
        wf_fold_rows.append({
            "Fold": f.fold_id,
            "Train Range": f"{f.train_start_cycle} to {f.train_end_cycle} ({f.num_train_cycles}m)",
            "Test Range": f"{f.test_start_cycle} to {f.test_end_cycle} ({f.num_test_cycles}m)",
            "Chosen Z-Score Min": f.chosen_params.get("zscore_min"),
            "Chosen Pred VRP Min": f.chosen_params.get("pred_vrp_min"),
            "In-Sample Sharpe": round(f.in_sample_sharpe, 2),
            "Out-of-Sample Sharpe": round(f.out_of_sample_sharpe, 2),
        })
    wf_folds_df = pd.DataFrame(wf_fold_rows)

    # 10. Save Tables to Reports
    save_tables_to_disk({
        "strategy_comparison": strat_comp_df,
        "held_out_comparison": held_out_comp_df,
        "regime_breakdown": regime_df,
        "walkforward_folds": wf_folds_df,
        "slippage_sweep": sweep_df,
        "execution_timing_comparison": timing_comp_df,
    }, output_dir=rep_path, data_mode=data_mode)

    # Save Trades Log CSV
    for rule_name, trades in trades_dict.items():
        trades = trades.copy()
        trades["data_mode"] = data_mode
        trades["data_mode_label"] = mode_label
        trades["Data Mode"] = f"{data_mode}: {mode_label}"
        trades.to_csv(rep_path / f"trades_{rule_name}.csv", index=False)

    # 11. Generate and Save Figures
    plot_vrp_distribution(vrp_df, save_path=rep_path / "vrp_distribution.png", is_synthetic=is_synthetic, data_mode=data_mode)
    plot_equity_curves(trades_dict, save_path=rep_path / "equity_curves.png", is_synthetic=is_synthetic, data_mode=data_mode)
    plot_drawdowns(trades_dict, save_path=rep_path / "drawdowns.png", is_synthetic=is_synthetic, data_mode=data_mode)
    plot_regime_bars(regime_df, save_path=rep_path / "regime_bars.png", is_synthetic=is_synthetic, data_mode=data_mode)
    plot_strategy_comparison(
        strat_comp_df,
        save_path=rep_path / "strategy_comparison.png",
        is_synthetic=is_synthetic,
        data_mode=data_mode,
    )
    plot_vix_regimes(vix_df, save_path=rep_path / "vix_regimes.png", is_synthetic=is_synthetic, data_mode=data_mode)
    plot_variance_comparison(vrp_df, save_path=rep_path / "variance_comparison.png", is_synthetic=is_synthetic, data_mode=data_mode)
    plot_vrp_timeseries(vrp_df, save_path=rep_path / "vrp_timeseries.png", is_synthetic=is_synthetic, data_mode=data_mode)
    plot_strategy_cost_curves(
        trades_dict,
        save_path=rep_path / "gross_net_cumulative_returns.png",
        is_synthetic=is_synthetic,
        data_mode=data_mode,
    )
    plot_walkforward_sharpe(
        wf_folds_df,
        held_out_sharpe=held_out_ts.sharpe_ratio,
        save_path=rep_path / "walkforward_sharpe.png",
        is_synthetic=is_synthetic,
        data_mode=data_mode,
    )

    results_summary = {
        "config_hash": config_hash,
        "data_mode": data_mode,
        "data_mode_label": mode_label,
        "data_source": data_source,
        "is_synthetic": is_synthetic,
        "performance_assumptions": {
            "equity_convention": "Additive monthly P&L on fixed initial capital; position size does not compound or resize.",
            "option_pnl_sharpe": "Option P&L divided by fixed capital; no risk-free subtraction and no collateral yield.",
            "collateral_excess_sharpe": "Option P&L plus 6.5% annual yield on unreserved capital, less a 6.5% annual risk-free rate.",
            "margin_proxy_pct": float(strat_cfg.get("capital", {}).get("margin_proxy_pct", 0.20)),
            "margin_funding": "No separate debit financing charge; posted margin is modeled as reserved capital and idle cash earns the stated collateral yield.",
        },
        "market_data": {
            "source_rows": source_data_rows,
            "vix_rows": len(vix_df),
            "vix_date_range": [str(vix_df["date"].min().date()), str(vix_df["date"].max().date())],
            "nifty_rows": len(cash_df),
            "nifty_date_range": [str(cash_df["date"].min().date()), str(cash_df["date"].max().date())],
            "option_quote_rows": len(options_df),
        },
        "evaluation_split": {
            "held_out_months": held_out_months,
            "requested_held_out_months": requested_held_out_months,
            "walk_forward_min_train_cycles": min_train_cycles,
            "development_cycles": len(development_cycles),
            "development_cycle_range": (
                [development_cycles[0].cycle_id, development_cycles[-1].cycle_id]
                if development_cycles else []
            ),
            "held_out_cycles": len(held_out_cycles),
            "held_out_cycle_range": [
                held_out_cycles[0].cycle_id,
                held_out_cycles[-1].cycle_id,
            ],
            "selected_filter_thresholds": selected_filter_params,
            "development_selection_sharpe": selected_development_sharpe,
            "development_metrics": development_ts.to_dict(),
            "held_out_metrics": held_out_ts.to_dict(),
            "evaluation_note": (
                "Fixed 24-cycle matched comparison; filter thresholds were supplied frozen and no walk-forward fitting was performed."
                if fixed_window_report else "Walk-forward evaluation on the configured holdout."
            ),
        },
        "strategy_comparison": strat_comp_df.to_dict(orient="records"),
        "held_out_comparison": held_out_comp_df.to_dict(orient="records"),
        "vrp_stats": vrp_stats,
        "hac_regression": hac_res,
        "spa_vs_always_sell": spa_vs_always_sell,
        "spa_vs_cash": spa_vs_cash,
        "deflated_sharpe": {
            "best_sharpe": best_sharpe,
            "expected_max_null_sr": exp_max_sr,
            "dsr": dsr_val,
            "total_evaluated_configs": EvaluationCounter.get_count(),
        },
        "bootstrap_always_sell": boot_always,
        "bootstrap_filtered": boot_filtered,
    }

    # Save summary json
    with open(rep_path / "summary.json", "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2, default=str)

    logger.info("Pipeline execution completed successfully. Reports generated at: %s", rep_path)
    return results_summary


if __name__ == "__main__":
    run_full_pipeline()

