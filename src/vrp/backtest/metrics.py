"""Quantitative Performance Metrics, Risk Tear Sheets, and Tail Loss Analysis."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


@dataclass
class PerformanceTearSheet:
    """Comprehensive risk and return tear sheet for strategy evaluation."""
    total_trades: int
    executed_trades: int
    skipped_trades: int
    total_net_pnl: float
    total_gross_pnl: float
    total_transaction_costs: float
    total_return: float
    annualized_return: float
    annualized_vol: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    worst_month_return: float
    hit_rate_pct: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    win_loss_ratio: float
    skewness: float
    kurtosis: float
    cvar_5pct: float
    tail_loss_trades: List[dict]

    def to_dict(self) -> dict:
        return {
            "total_trades": self.total_trades,
            "executed_trades": self.executed_trades,
            "skipped_trades": self.skipped_trades,
            "total_net_pnl": self.total_net_pnl,
            "total_gross_pnl": self.total_gross_pnl,
            "total_transaction_costs": self.total_transaction_costs,
            "total_return_pct": self.total_return * 100.0,
            "annualized_return_pct": self.annualized_return * 100.0,
            "annualized_vol_pct": self.annualized_vol * 100.0,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "max_drawdown_pct": self.max_drawdown * 100.0,
            "worst_month_return_pct": self.worst_month_return * 100.0,
            "hit_rate_pct": self.hit_rate_pct,
            "profit_factor": self.profit_factor,
            "avg_win": self.avg_win,
            "avg_loss": self.avg_loss,
            "win_loss_ratio": self.win_loss_ratio,
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
            "cvar_5pct_pct": self.cvar_5pct * 100.0,
            "tail_loss_count": len(self.tail_loss_trades),
        }


def fixed_capital_returns(
    pnl_series: Union[pd.Series, np.ndarray],
    fixed_capital: float,
) -> np.ndarray:
    """Convert per-cycle P&L to returns on the same fixed starting capital."""
    if not np.isfinite(fixed_capital) or fixed_capital <= 0:
        raise ValueError("fixed_capital must be a positive finite number")
    return np.asarray(pnl_series, dtype=np.float64) / float(fixed_capital)


def compute_performance_metrics(
    returns_series: Union[pd.Series, np.ndarray],
    pnl_series: Optional[Union[pd.Series, np.ndarray]] = None,
    gross_pnl_series: Optional[Union[pd.Series, np.ndarray]] = None,
    costs_series: Optional[Union[pd.Series, np.ndarray]] = None,
    trade_meta: Optional[pd.DataFrame] = None,
    risk_free_rate: float = 0.065,
    annualization_factor: float = 12.0,  # 12 monthly cycles per year
) -> PerformanceTearSheet:
    """
    Compute rigorous quantitative performance metrics on monthly strategy return vectors.
    """
    rets = np.asarray(returns_series, dtype=np.float64)
    rets = rets[~np.isnan(rets)]

    n_obs = len(rets)
    if n_obs == 0:
        return PerformanceTearSheet(
            0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, []
        )

    # Compounding equity curve
    equity_curve = np.cumprod(1.0 + rets)
    total_return = float(equity_curve[-1] - 1.0)

    # Annualized return
    years = n_obs / annualization_factor
    ann_return = float((1.0 + total_return) ** (1.0 / max(years, 1.0 / 12.0)) - 1.0) if total_return > -1.0 else -1.0

    # Annualized volatility
    mean_ret = float(np.mean(rets))
    std_ret = float(np.std(rets, ddof=1)) if n_obs > 1 else 0.0
    ann_vol = float(std_ret * np.sqrt(annualization_factor))

    # Sharpe Ratio (annualized excess return over risk-free rate)
    rf_monthly = (1.0 + risk_free_rate) ** (1.0 / annualization_factor) - 1.0
    excess_rets = rets - rf_monthly
    sharpe = float((np.mean(excess_rets) / std_ret) * np.sqrt(annualization_factor)) if std_ret > 1e-8 else 0.0

    # Sortino Ratio (downside deviation relative to rf_monthly)
    downside_diff = np.minimum(rets - rf_monthly, 0.0)
    downside_std = float(np.sqrt(np.mean(downside_diff ** 2)))
    sortino = float((np.mean(excess_rets) / downside_std) * np.sqrt(annualization_factor)) if downside_std > 1e-8 else 0.0

    # Maximum Drawdown
    peaks = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - peaks) / peaks
    max_dd = float(np.min(drawdowns))  # negative number e.g. -0.25

    # Hit Rate and Win/Loss
    wins = rets[rets > 0]
    losses = rets[rets < 0]
    hit_rate = float(len(wins) / n_obs * 100.0)
    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
    win_loss_ratio = float(abs(avg_win / avg_loss)) if avg_loss != 0 else np.nan

    sum_wins = float(np.sum(wins))
    sum_losses = float(abs(np.sum(losses)))
    profit_factor = float(sum_wins / sum_losses) if sum_losses > 1e-8 else (np.inf if sum_wins > 0 else 0.0)

    # Skewness and Kurtosis
    m3 = np.mean((rets - mean_ret) ** 3)
    m4 = np.mean((rets - mean_ret) ** 4)
    skew = float(m3 / (std_ret ** 3)) if std_ret > 1e-8 else 0.0
    kurt = float(m4 / (std_ret ** 4) - 3.0) if std_ret > 1e-8 else 0.0

    # CVaR (Expected Shortfall at 5%)
    cutoff_q5 = np.percentile(rets, 5.0)
    tail_losses_q5 = rets[rets <= cutoff_q5]
    cvar_5 = float(np.mean(tail_losses_q5)) if len(tail_losses_q5) > 0 else float(cutoff_q5)

    worst_month = float(np.min(rets))

    # PnL sums
    tot_pnl = float(np.sum(pnl_series)) if pnl_series is not None else 0.0
    tot_gross = float(np.sum(gross_pnl_series)) if gross_pnl_series is not None else tot_pnl
    tot_costs = float(np.sum(costs_series)) if costs_series is not None else (tot_gross - tot_pnl)

    # Explicit Tail-Loss Trades (> 3 sigma loss or during COVID 2020)
    tail_trade_records = []
    if trade_meta is not None and not trade_meta.empty and len(trade_meta) == len(rets):
        trade_meta = trade_meta.copy()
        trade_meta["ret"] = rets
        three_sigma_cutoff = mean_ret - 3.0 * std_ret

        for idx, row in trade_meta.iterrows():
            r = row["ret"]
            dt = pd.to_datetime(row.get("entry_date", row.get("date", None)))
            is_covid = (dt >= pd.Timestamp("2020-02-01")) and (dt <= pd.Timestamp("2020-06-30")) if dt else False
            is_tail = (r <= three_sigma_cutoff) or is_covid

            if is_tail:
                tail_trade_records.append({
                    "cycle_id": row.get("cycle_id", f"Cycle_{idx}"),
                    "entry_date": str(dt.date()) if dt else "N/A",
                    "return_pct": float(r * 100.0),
                    "net_pnl": float(row.get("net_pnl", 0.0)),
                    "vix_entry": float(row.get("vix_entry", 0.0)),
                    "reason": "COVID 2020 Cycle" if is_covid else f"> 3-Sigma Loss ({r:.2%})",
                })

    return PerformanceTearSheet(
        total_trades=n_obs,
        executed_trades=n_obs,
        skipped_trades=0,
        total_net_pnl=tot_pnl,
        total_gross_pnl=tot_gross,
        total_transaction_costs=tot_costs,
        total_return=total_return,
        annualized_return=ann_return,
        annualized_vol=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        worst_month_return=worst_month,
        hit_rate_pct=hit_rate,
        profit_factor=profit_factor,
        avg_win=avg_win,
        avg_loss=avg_loss,
        win_loss_ratio=win_loss_ratio,
        skewness=skew,
        kurtosis=kurt,
        cvar_5pct=cvar_5,
        tail_loss_trades=tail_trade_records,
    )

