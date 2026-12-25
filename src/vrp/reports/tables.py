"""Reporting Tables: Regime Splits, Strategy Comparisons, and LaTeX Exporters."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from vrp.backtest.metrics import compute_performance_metrics, fixed_capital_returns


def assign_regime(
    dt: pd.Timestamp,
    covid_start: str = "2020-02-01",
    covid_end: str = "2020-06-30",
    post_sebi_start: str = "2024-10-01",
) -> str:
    """Classify a trade date into one of four distinct macroeconomic regimes."""
    t = pd.to_datetime(dt)
    c_start = pd.Timestamp(covid_start)
    c_end = pd.Timestamp(covid_end)
    sebi_start = pd.Timestamp(post_sebi_start)

    if t < c_start:
        return "1. Pre-2020"
    elif c_start <= t <= c_end:
        return "2. COVID-19 (Feb-Jun 2020)"
    elif c_end < t < sebi_start:
        return "3. 2021-2024 Post-COVID"
    else:
        return "4. Post-SEBI Reforms (Oct 2024+)"


def compute_regime_table(
    trade_df: pd.DataFrame,
    regime_config: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Generate comprehensive performance table segmented by market regime, net of all costs.
    """
    if trade_df.empty:
        return pd.DataFrame()

    cfg = regime_config or {}
    c_start = cfg.get("covid_start", "2020-02-01")
    c_end = cfg.get("covid_end", "2020-06-30")
    sebi_start = cfg.get("post_sebi_rules_start", "2024-10-01")

    df = trade_df.copy()
    df["regime"] = df["entry_date"].apply(
        lambda d: assign_regime(d, covid_start=c_start, covid_end=c_end, post_sebi_start=sebi_start)
    )

    rows = []
    # Include all regimes plus Full Period
    regimes = sorted(df["regime"].unique())
    regimes_to_eval = [("Full Period", df)] + [(r, df[df["regime"] == r]) for r in regimes]

    for label, subset in regimes_to_eval:
        executed = subset[~subset["skipped"]].copy()
        n_cycles = len(subset)
        n_executed = len(executed)

        if n_executed == 0:
            rows.append({
                "Regime": label,
                "Cycles": n_cycles,
                "Executed": 0,
                "Total Net PnL (INR)": 0.0,
                "Gross PnL (INR)": 0.0,
                "Total Costs (INR)": 0.0,
                "Net Return (%)": 0.0,
                "Ann. Net Return (%)": 0.0,
                "Ann. Net Vol (%)": 0.0,
                "Net Sharpe": 0.0,
                "Net Sortino": 0.0,
                "Max DD (%)": 0.0,
                "Hit Rate (%)": 0.0,
                "Profit Factor": 0.0,
                "Tail Losses": 0,
            })
            continue

        ts = compute_performance_metrics(
            returns_series=subset["return_on_capital"],
            pnl_series=subset["net_pnl"],
            gross_pnl_series=subset["gross_pnl"],
            costs_series=subset["total_costs"],
            trade_meta=subset,
        )

        rows.append({
            "Regime": label,
            "Cycles": n_cycles,
            "Executed": n_executed,
            "Total Net PnL (INR)": round(ts.total_net_pnl, 2),
            "Gross PnL (INR)": round(ts.total_gross_pnl, 2),
            "Total Costs (INR)": round(ts.total_transaction_costs, 2),
            "Net Return (%)": round(ts.total_return * 100.0, 2),
            "Ann. Net Return (%)": round(ts.annualized_return * 100.0, 2),
            "Ann. Net Vol (%)": round(ts.annualized_vol * 100.0, 2),
            "Net Sharpe": round(ts.sharpe_ratio, 2),
            "Net Sortino": round(ts.sortino_ratio, 2),
            "Max DD (%)": round(ts.max_drawdown * 100.0, 2),
            "Hit Rate (%)": round(ts.hit_rate_pct, 1),
            "Profit Factor": round(ts.profit_factor, 2) if not np.isinf(ts.profit_factor) else 999.0,
            "Tail Losses": len(ts.tail_loss_trades),
        })

    return pd.DataFrame(rows)


def build_comparison_row(
    label: str,
    trade_df: pd.DataFrame,
    fixed_capital: float,
) -> dict:
    """Build gross/net metrics using fixed-capital returns for every cycle."""
    if trade_df.empty:
        return {
            "Strategy / Rule": label,
            "Executed Trades": 0,
            "Skipped Trades": 0,
            "Gross PnL (INR)": 0.0,
            "Net PnL (INR)": 0.0,
            "Total Costs (INR)": 0.0,
            "Gross Win Rate (%)": 0.0,
            "Net Win Rate (%)": 0.0,
            "Gross Ann. Return (%)": 0.0,
            "Net Ann. Return (%)": 0.0,
            "Gross Volatility (%)": 0.0,
            "Net Volatility (%)": 0.0,
            "Gross Sharpe": 0.0,
            "Net Sharpe": 0.0,
            "Gross option-P&L Sharpe (no RF)": 0.0,
            "Net option-P&L Sharpe (no RF)": 0.0,
            "Gross collateral-excess Sharpe": 0.0,
            "Net collateral-excess Sharpe": 0.0,
            "Gross Max DD (%)": 0.0,
            "Net Max DD (%)": 0.0,
        }

    executed = trade_df[~trade_df["skipped"]]
    gross_returns = fixed_capital_returns(trade_df["gross_pnl"], fixed_capital)
    net_returns = trade_df["return_on_capital"].to_numpy(dtype=np.float64)
    zeros = np.zeros(len(trade_df), dtype=np.float64)
    gross = compute_performance_metrics(
        gross_returns,
        trade_df["gross_pnl"],
        trade_df["gross_pnl"],
        zeros,
        trade_df,
    )
    net = compute_performance_metrics(
        net_returns,
        trade_df["net_pnl"],
        trade_df["gross_pnl"],
        trade_df["total_costs"],
        trade_df,
    )
    executed_count = len(executed)
    gross_win_rate = (
        float((executed["gross_pnl"] > 0).mean() * 100.0)
        if executed_count
        else 0.0
    )
    net_win_rate = (
        float((executed["net_pnl"] > 0).mean() * 100.0)
        if executed_count
        else 0.0
    )
    return {
        "Strategy / Rule": label,
        "Executed Trades": executed_count,
        "Skipped Trades": int(trade_df["skipped"].sum()),
        "Gross PnL (INR)": round(gross.total_gross_pnl, 2),
        "Net PnL (INR)": round(net.total_net_pnl, 2),
        "Total Costs (INR)": round(net.total_transaction_costs, 2),
        "Gross Win Rate (%)": round(gross_win_rate, 1),
        "Net Win Rate (%)": round(net_win_rate, 1),
        "Gross Ann. Return (%)": round(gross.annualized_return * 100.0, 2),
        "Net Ann. Return (%)": round(net.annualized_return * 100.0, 2),
        "Gross Volatility (%)": round(gross.annualized_vol * 100.0, 2),
        "Net Volatility (%)": round(net.annualized_vol * 100.0, 2),
        "Gross Sharpe": round(gross.sharpe_ratio, 2),
        "Net Sharpe": round(net.sharpe_ratio, 2),
        "Gross option-P&L Sharpe (no RF)": round(gross.sharpe_ratio, 2),
        "Net option-P&L Sharpe (no RF)": round(net.sharpe_ratio, 2),
        "Gross collateral-excess Sharpe": round(gross.collateral_excess_sharpe, 2),
        "Net collateral-excess Sharpe": round(net.collateral_excess_sharpe, 2),
        "Gross Max DD (%)": round(gross.max_drawdown * 100.0, 2),
        "Net Max DD (%)": round(net.max_drawdown * 100.0, 2),
    }


def export_dataframe_to_latex(
    df: pd.DataFrame,
    caption: str = "Performance Summary",
    label: str = "tab:performance",
) -> str:
    """Format DataFrame as a clean, publication-grade LaTeX booktabs table."""
    latex_code = df.to_latex(
        index=False,
        caption=caption,
        label=label,
        escape=True,
    )
    return latex_code


def save_tables_to_disk(
    tables_dict: Dict[str, pd.DataFrame],
    output_dir: Union[str, Path] = "reports",
    data_mode: Optional[str] = None,
) -> None:
    """Save tables to CSV and LaTeX."""
    from vrp.data.modes import get_data_mode_label

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    mode_label = (
        f"{data_mode}: {get_data_mode_label(data_mode)}"
        if data_mode is not None
        else None
    )

    for name, df in tables_dict.items():
        table = df.copy()
        if mode_label is not None:
            table.insert(0, "Data Mode", mode_label)
        csv_file = out_path / f"{name}.csv"
        tex_file = out_path / f"{name}.tex"

        table.to_csv(csv_file, index=False)
        with open(tex_file, "w", encoding="utf-8") as f:
            caption = f"Strategy Report: {name}"
            if mode_label is not None:
                caption = f"{caption} — {mode_label}"
            f.write(export_dataframe_to_latex(table, caption=caption))

