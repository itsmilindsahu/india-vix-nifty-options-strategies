"""Figure Generation: Publication-grade plots with mandatory synthetic watermarking."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from vrp.data.modes import get_data_mode_label

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def add_synthetic_watermark(ax: plt.Axes, text: str = "SYNTHETIC DATA") -> None:
    """Add a prominent diagonal watermark across the plot when running in synthetic mode."""
    ax.text(
        0.5,
        0.5,
        text,
        transform=ax.transAxes,
        fontsize=28,
        color="crimson",
        alpha=0.18,
        ha="center",
        va="center",
        rotation=30,
        fontweight="bold",
        zorder=100,
    )


def _mode_suffix(data_mode: Optional[str], is_synthetic: bool) -> str:
    if data_mode is not None:
        return f" | {data_mode}: {get_data_mode_label(data_mode)}"
    return " [SYNTHETIC DATA]" if is_synthetic else ""


def plot_vrp_distribution(
    vrp_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    is_synthetic: bool = False,
    data_mode: Optional[str] = None,
) -> plt.Figure:
    """Plot VRP histogram, density curve, zero marker, and summary box."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)

    clean_vrp = vrp_df["vrp"].dropna()
    mean_val = float(clean_vrp.mean())
    median_val = float(clean_vrp.median())
    pct_neg = float((clean_vrp < 0).mean() * 100.0)

    sns.histplot(clean_vrp, bins=40, kde=True, color="#1f77b4", alpha=0.6, ax=ax, stat="density")
    ax.axvline(0, color="black", linestyle="--", linewidth=1.5, label="VRP = 0")
    ax.axvline(mean_val, color="green", linestyle="-", linewidth=2.0, label=f"Mean: {mean_val:.4f}")
    ax.axvline(median_val, color="orange", linestyle=":", linewidth=2.0, label=f"Median: {median_val:.4f}")

    title_suffix = _mode_suffix(data_mode, is_synthetic)
    ax.set_title(f"Nifty 50 Forward Variance Risk Premium (VRP) Distribution{title_suffix}", fontsize=13, fontweight="bold")
    ax.set_xlabel("VRP = (VIX / 100)^2 - RV_forward", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)

    textstr = f"Sample Size: {len(clean_vrp)}\n% Days Negative: {pct_neg:.1f}%\nMean: {mean_val:.4f}\nStd: {clean_vrp.std():.4f}"
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.4)
    ax.text(0.70, 0.95, textstr, transform=ax.transAxes, fontsize=10, verticalalignment="top", bbox=props)

    ax.legend(loc="upper left")

    if is_synthetic:
        add_synthetic_watermark(ax)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_equity_curves(
    trades_by_rule: Dict[str, pd.DataFrame],
    save_path: Optional[Union[str, Path]] = None,
    is_synthetic: bool = False,
    data_mode: Optional[str] = None,
) -> plt.Figure:
    """Plot Gross vs Net Compounding Equity Curves for each strategy rule."""
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=200)

    colors = {
        "always_sell": "#1f77b4",
        "filtered": "#2ca02c",
        "vix_scaled": "#ff7f0e",
    }

    for rule_name, df in trades_by_rule.items():
        if df.empty:
            continue
        sorted_df = df.sort_values("entry_date").copy()
        color = colors.get(rule_name, "navy")

        # Net compounding curve
        net_ret = sorted_df["return_on_capital"].fillna(0.0)
        net_curve = np.cumprod(1.0 + net_ret)

        gross_ret = sorted_df["gross_return_on_capital"].fillna(0.0)
        gross_curve = np.cumprod(1.0 + gross_ret)

        dates = sorted_df["entry_date"]
        ax.plot(dates, net_curve, label=f"{rule_name} (Net)", color=color, linewidth=2.0)
        ax.plot(dates, gross_curve, label=f"{rule_name} (Gross)", color=color, linestyle="--", alpha=0.5, linewidth=1.2)

    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    title_suffix = _mode_suffix(data_mode, is_synthetic)
    ax.set_title(f"Cumulative Performance: Gross vs Net of Transaction Costs{title_suffix}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Cycle Entry Date", fontsize=11)
    ax.set_ylabel("Growth of fixed capital (INR 1.0 base)", fontsize=11)
    ax.legend(loc="upper left", frameon=True)

    if is_synthetic:
        add_synthetic_watermark(ax)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_drawdowns(
    trades_by_rule: Dict[str, pd.DataFrame],
    save_path: Optional[Union[str, Path]] = None,
    is_synthetic: bool = False,
    data_mode: Optional[str] = None,
) -> plt.Figure:
    """Plot underwater drawdown profiles over time."""
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=200)

    colors = {"always_sell": "#1f77b4", "filtered": "#2ca02c", "vix_scaled": "#ff7f0e"}

    for rule_name, df in trades_by_rule.items():
        if df.empty:
            continue
        sorted_df = df.sort_values("entry_date").copy()
        net_ret = sorted_df["return_on_capital"].fillna(0.0)
        net_curve = np.cumprod(1.0 + net_ret)
        peak = np.maximum.accumulate(net_curve)
        dd = (net_curve - peak) / peak

        color = colors.get(rule_name, "navy")
        ax.plot(sorted_df["entry_date"], dd * 100.0, label=rule_name, color=color, linewidth=1.8)

    title_suffix = _mode_suffix(data_mode, is_synthetic)
    ax.set_title(f"Strategy Drawdown Profiles (% Under Peak){title_suffix}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Cycle Entry Date", fontsize=11)
    ax.set_ylabel("Drawdown (%)", fontsize=11)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
    ax.legend(loc="lower left", frameon=True)

    if is_synthetic:
        add_synthetic_watermark(ax)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_regime_bars(
    regime_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    is_synthetic: bool = False,
    data_mode: Optional[str] = None,
) -> plt.Figure:
    """Bar chart comparing Net Annualized Return and Sharpe Ratio across regimes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=200)

    plot_data = regime_df[regime_df["Regime"] != "Full Period"].copy()
    if plot_data.empty:
        plot_data = regime_df.copy()

    regimes = plot_data["Regime"]
    x = np.arange(len(regimes))
    width = 0.55

    # Returns bar
    ret_bars = ax1.bar(x, plot_data["Ann. Net Return (%)"], width, color="#2b5c8f")
    title_suffix = _mode_suffix(data_mode, is_synthetic)
    ax1.set_title("Annualized Net Return by Regime (%)", fontweight="bold", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, rotation=25, ha="right", fontsize=9)
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_ylabel("Return (%)")

    # Sharpe bar
    sharpe_bars = ax2.bar(x, plot_data["Net Sharpe"], width, color="#388e3c")
    ax2.set_title("Net Sharpe Ratio by Regime", fontweight="bold", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes, rotation=25, ha="right", fontsize=9)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Sharpe Ratio")

    fig.suptitle(f"Macroeconomic Regime Breakdown{title_suffix}", fontsize=13, fontweight="bold", y=1.02)

    if is_synthetic:
        add_synthetic_watermark(ax1)
        add_synthetic_watermark(ax2)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_vix_regimes(
    vix_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    is_synthetic: bool = False,
    data_mode: Optional[str] = None,
) -> plt.Figure:
    """Plot India VIX with the project's four historical regime bands."""
    data = vix_df.sort_values("date").copy()
    dates = pd.to_datetime(data["date"])
    fig, ax = plt.subplots(figsize=(12, 5), dpi=200)
    ax.plot(dates, data["close"], color="#d97706", linewidth=1.0, label="India VIX")

    data_start = dates.min()
    data_end = dates.max()
    regimes = [
        ("Pre-COVID", data_start, pd.Timestamp("2020-02-01"), "#8da0cb"),
        ("COVID", pd.Timestamp("2020-02-01"), pd.Timestamp("2020-07-01"), "#fc8d62"),
        ("Post-COVID", pd.Timestamp("2020-07-01"), pd.Timestamp("2024-10-01"), "#66c2a5"),
        ("Post-SEBI rules", pd.Timestamp("2024-10-01"), data_end, "#e78ac3"),
    ]
    for label, start, end, color in regimes:
        start = max(start, data_start)
        end = min(end, data_end)
        if start >= end:
            continue
        ax.axvspan(
            start,
            end,
            color=color,
            alpha=0.16,
            label=label,
            linewidth=0,
        )
    ax.lines[0].set_zorder(3)
    ax.set_title(f"India VIX Through Market Regimes{_mode_suffix(data_mode, is_synthetic)}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("India VIX (close)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", ncol=2, frameon=True)
    if is_synthetic:
        add_synthetic_watermark(ax)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_variance_comparison(
    vrp_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    is_synthetic: bool = False,
    data_mode: Optional[str] = None,
) -> plt.Figure:
    """Show implied and subsequent realized variance as series and paired values."""
    data = vrp_df.dropna(subset=["implied_var", "rv_forward"]).sort_values("date").copy()
    dates = pd.to_datetime(data["date"])
    fig, (series_ax, scatter_ax) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=200)
    series_ax.plot(dates, data["implied_var"], color="#3267a8", linewidth=0.9, label="Implied variance (VIX²)")
    series_ax.plot(dates, data["rv_forward"], color="#e07a2d", linewidth=0.9, alpha=0.8, label="Subsequent realized variance")
    series_ax.set_title("Variance by Signal Date (RV is ex-post)", fontsize=11, fontweight="bold")
    series_ax.set_xlabel("Signal date")
    series_ax.set_ylabel("Annualized variance")
    series_ax.legend(loc="upper left", fontsize=8)
    series_ax.grid(alpha=0.25)

    x_values = data["implied_var"].to_numpy(dtype=float)
    y_values = data["rv_forward"].to_numpy(dtype=float)
    scatter_ax.scatter(x_values, y_values, s=9, alpha=0.25, color="#3267a8", edgecolors="none")
    limits = [
        float(min(np.min(x_values), np.min(y_values))),
        float(max(np.max(x_values), np.max(y_values))),
    ]
    scatter_ax.plot(limits, limits, color="#d62728", linestyle="--", linewidth=1.4, label="45-degree equality")
    scatter_ax.set_xlim(limits)
    scatter_ax.set_ylim(limits)
    scatter_ax.set_aspect("equal", adjustable="box")
    scatter_ax.set_title("Implied vs Subsequent Realized Variance", fontsize=11, fontweight="bold")
    scatter_ax.set_xlabel("Implied variance (VIX / 100)²")
    scatter_ax.set_ylabel("Subsequent realized variance")
    scatter_ax.legend(loc="upper left", fontsize=8)
    scatter_ax.grid(alpha=0.25)

    fig.suptitle(
        f"Implied Variance vs Subsequently Realized Variance{_mode_suffix(data_mode, is_synthetic)}",
        fontsize=13,
        fontweight="bold",
    )
    if is_synthetic:
        add_synthetic_watermark(series_ax)
        add_synthetic_watermark(scatter_ax)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_vrp_timeseries(
    vrp_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    is_synthetic: bool = False,
    data_mode: Optional[str] = None,
    rolling_window: int = 252,
) -> plt.Figure:
    """Plot ex-post VRP and a trailing, non-centered rolling mean."""
    data = vrp_df.sort_values("date").copy()
    data["rolling_mean"] = data["vrp"].rolling(
        window=rolling_window,
        min_periods=min(60, rolling_window),
    ).mean()
    fig, ax = plt.subplots(figsize=(12, 5), dpi=200)
    dates = pd.to_datetime(data["date"])
    ax.plot(dates, data["vrp"], color="#3267a8", linewidth=0.7, alpha=0.55, label="VRP (ex-post)")
    ax.plot(dates, data["rolling_mean"], color="#d62728", linewidth=1.8, label=f"Trailing {rolling_window}-observation mean")
    ax.axhline(0, color="black", linestyle="--", linewidth=1.0, label="Zero VRP")
    ax.set_title(f"Variance Risk Premium Through Time{_mode_suffix(data_mode, is_synthetic)}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Signal date")
    ax.set_ylabel("VRP (annualized variance)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    if is_synthetic:
        add_synthetic_watermark(ax)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_strategy_cost_curves(
    trades_by_rule: Dict[str, pd.DataFrame],
    save_path: Optional[Union[str, Path]] = None,
    is_synthetic: bool = False,
    data_mode: Optional[str] = None,
) -> plt.Figure:
    """Compare gross and net fixed-capital cumulative returns for three straddle rules."""
    colors = {"always_sell": "#1f77b4", "filtered": "#2ca02c", "vix_scaled": "#ff7f0e"}
    fig, ax = plt.subplots(figsize=(12, 6), dpi=200)
    for rule_name in ("always_sell", "filtered", "vix_scaled"):
        trades = trades_by_rule.get(rule_name)
        if trades is None or trades.empty:
            continue
        data = trades.sort_values("entry_date").copy()
        gross = data["gross_return_on_capital"].fillna(0.0).to_numpy(dtype=float)
        net = data["return_on_capital"].fillna(0.0).to_numpy(dtype=float)
        gross_curve = np.cumprod(1.0 + gross) - 1.0
        net_curve = np.cumprod(1.0 + net) - 1.0
        dates = pd.to_datetime(data["entry_date"])
        ax.plot(dates, gross_curve * 100.0, color=colors[rule_name], linestyle="--", alpha=0.55, linewidth=1.2, label=f"{rule_name} gross")
        ax.plot(dates, net_curve * 100.0, color=colors[rule_name], linewidth=1.8, label=f"{rule_name} net")
    ax.axhline(0, color="black", linestyle=":", linewidth=0.9)
    ax.set_title(
        f"Gross vs Net Cumulative Returns by Straddle Rule{_mode_suffix(data_mode, is_synthetic)}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Cycle entry date")
    ax.set_ylabel("Cumulative return on fixed capital (%)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", ncol=2, fontsize=8, frameon=True)
    if is_synthetic:
        add_synthetic_watermark(ax)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_strategy_comparison(
    comparison_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    is_synthetic: bool = False,
    data_mode: Optional[str] = None,
) -> plt.Figure:
    """Compare gross and net annualized return and maximum drawdown."""
    data = comparison_df.copy()
    labels = data["Strategy / Rule"].astype(str).tolist()
    y = np.arange(len(data))
    height = 0.36
    fig, (return_ax, drawdown_ax) = plt.subplots(
        1,
        2,
        figsize=(14, max(5.5, 0.65 * len(data))),
        dpi=200,
        sharey=True,
    )

    return_ax.barh(y - height / 2, data["Gross Ann. Return (%)"], height, label="Gross", color="#3267a8")
    return_ax.barh(y + height / 2, data["Net Ann. Return (%)"], height, label="Net", color="#e07a2d")
    return_ax.set_title("Annualized Return")
    return_ax.set_xlabel("Return (%)")
    return_ax.axvline(0, color="black", linewidth=0.8)
    return_ax.legend(loc="best")

    drawdown_ax.barh(y - height / 2, data["Gross Max DD (%)"], height, label="Gross", color="#3267a8")
    drawdown_ax.barh(y + height / 2, data["Net Max DD (%)"], height, label="Net", color="#e07a2d")
    drawdown_ax.set_title("Maximum Drawdown")
    drawdown_ax.set_xlabel("Drawdown (%)")
    drawdown_ax.axvline(0, color="black", linewidth=0.8)
    drawdown_ax.tick_params(labelleft=False)

    return_ax.set_yticks(y, labels)
    return_ax.invert_yaxis()
    fig.suptitle(
        f"Core 1 Strategy Comparison{_mode_suffix(data_mode, is_synthetic)}",
        fontsize=13,
        fontweight="bold",
    )
    if is_synthetic:
        add_synthetic_watermark(return_ax)
        add_synthetic_watermark(drawdown_ax)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_walkforward_sharpe(
    folds_df: pd.DataFrame,
    held_out_sharpe: float,
    save_path: Optional[Union[str, Path]] = None,
    is_synthetic: bool = False,
    data_mode: Optional[str] = None,
) -> plt.Figure:
    """Plot walk-forward fold Sharpe pairs and final held-out OOS Sharpe."""
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=200)
    folds = (
        folds_df.sort_values("Fold").copy()
        if not folds_df.empty
        else pd.DataFrame(columns=["Fold", "In-Sample Sharpe", "Out-of-Sample Sharpe"])
    )
    labels = [f"Fold {int(fold)}" for fold in folds["Fold"]] + ["Final held-out"]
    x = np.arange(len(labels))
    width = 0.36
    in_sample = folds["In-Sample Sharpe"].to_numpy(dtype=float) if not folds.empty else np.array([])
    out_sample = folds["Out-of-Sample Sharpe"].to_numpy(dtype=float) if not folds.empty else np.array([])
    ax.bar(x[:-1] - width / 2, in_sample, width, color="#3267a8", label="In-sample")
    ax.bar(x[:-1] + width / 2, out_sample, width, color="#e07a2d", label="Walk-forward OOS")
    ax.bar(x[-1], held_out_sharpe, width, color="#7b61a8", label="Held-out OOS")
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylabel("Sharpe ratio")
    ax.set_title(
        f"Walk-Forward and Held-Out Sharpe by Period{_mode_suffix(data_mode, is_synthetic)}",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best", frameon=True)
    if is_synthetic:
        add_synthetic_watermark(ax)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig

