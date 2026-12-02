"""
Streamlit demo dashboard for Nifty 50 VRP selling strategy.

Tabs:
  0 - Data Health
  1 - VRP Distribution
  2 - Strategy Builder
  3 - Equity Curve & Drawdown
  4 - Walk-Forward Folds
  5 - Significance
  6 - Regime Table
  7 - Trade Log

Launch:
    Install the project in editable mode, then run from the repository root:
    python -m streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Path setup – allow running from any directory
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page config (must be first st call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Nifty VRP Dashboard",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Lazy imports (heavy libs)
# ---------------------------------------------------------------------------
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = _REPO
DATA_PROC = REPO_ROOT / "data" / "processed"
REPORTS = REPO_ROOT / "reports"
CONFIG_DIR = REPO_ROOT / "config"


# ---------------------------------------------------------------------------
# Helper: load data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_parquets():
    vix = pd.read_parquet(DATA_PROC / "vix.parquet")
    cash = pd.read_parquet(DATA_PROC / "cash.parquet")
    opts = pd.read_parquet(DATA_PROC / "options.parquet")
    return vix, cash, opts


@st.cache_data(show_spinner=False)
def load_summary() -> dict:
    p = REPORTS / "summary.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


@st.cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame:
    p = REPORTS / name
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_png(name: str) -> bytes | None:
    p = REPORTS / name
    if p.exists():
        return p.read_bytes()
    return None


# ---------------------------------------------------------------------------
# Detect synthetic mode
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def is_synthetic_mode() -> bool:
    summary = load_summary()
    return summary.get("is_synthetic", True)


def data_mode_suffix() -> str:
    mode = load_summary().get("data_mode", "synthetic")
    labels = {
        "real_options": "REAL NSE OPTIONS",
        "simulated_bs": "SIMULATED PREMIUMS - not NSE prices",
        "synthetic": "SYNTHETIC",
    }
    return f" [{mode}: {labels.get(mode, mode)}]"


# ---------------------------------------------------------------------------
# Data mode banner
# ---------------------------------------------------------------------------
def show_synthetic_banner():
    summary = load_summary()
    mode = summary.get("data_mode", "synthetic")
    if mode == "synthetic":
        st.error(
            "⚠️  **SYNTHETIC DATA MODE** — All data, signals, trades, statistics and "
            "figures on this dashboard were generated from a calibrated simulation "
            "(Heston + VRP premium). No real NSE / India VIX market data were used. "
            "Results **cannot** be used to infer real-world trading performance.",
            icon="🧪",
        )
    elif mode == "simulated_bs":
        st.warning(
            "**Data mode: simulated_bs. SIMULATED PREMIUMS - not NSE prices.** "
            "Real VIX and Nifty data are paired with Black-Scholes option premiums.",
            icon="⚠️",
        )
    elif mode == "real_options":
        st.info(
            "**Data mode: real_options.** Real VIX, Nifty, and NSE bhavcopy option "
            "prices are used; backtest fills and margin remain modeled assumptions."
        )
    else:
        st.warning(f"**Data mode: {mode}.** Mode provenance is unavailable or unrecognized.")


# ---------------------------------------------------------------------------
# Sidebar: pipeline controls
# ---------------------------------------------------------------------------
def sidebar():
    st.sidebar.title("VRP Dashboard")
    st.sidebar.markdown("---")

    summary = load_summary()
    data_mode = summary.get("data_mode", "unknown")
    st.sidebar.info(f"Data mode: {data_mode}")
    if data_mode == "simulated_bs":
        st.sidebar.warning("SIMULATED PREMIUMS - not NSE prices")
    elif data_mode == "synthetic":
        st.sidebar.warning("SYNTHETIC data")
    elif data_mode == "real_options":
        st.sidebar.success("Real NSE bhavcopy option prices")

    st.sidebar.markdown("---")
    st.sidebar.markdown("Core 1 backtest reports from the latest pipeline run")
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Data: NSE India VIX + Nifty 50. Strategy: short ATM straddle / iron condor. "
        "Cost model: STT, brokerage, exchange fees, GST, slippage."
    )


# ---------------------------------------------------------------------------
# Tab 0 — Data Health
# ---------------------------------------------------------------------------
def tab_data_health():
    st.header("📋 Data Health")
    show_synthetic_banner()

    try:
        vix, cash, opts = load_parquets()
    except Exception as e:
        st.error(f"Could not load parquet files: {e}")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("VIX rows", f"{len(vix):,}")
    col2.metric("Nifty cash rows", f"{len(cash):,}")
    col3.metric("Options rows", f"{len(opts):,}")

    st.subheader("VIX Series")
    st.dataframe(vix.describe().T.round(4), use_container_width=True)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(pd.to_datetime(vix["date"]), vix["close"], lw=0.8, color="orange")
    axes[0].set_ylabel("India VIX")
    axes[0].set_title("India VIX (close)" + data_mode_suffix())
    axes[0].axhspan(30, vix["close"].max() + 5, alpha=0.1, color="red", label=">30 (elevated)")
    axes[0].legend(fontsize=8)

    axes[1].plot(pd.to_datetime(cash["date"]), cash["close"], lw=0.8, color="steelblue")
    axes[1].set_ylabel("Nifty 50")
    axes[1].set_title("Nifty 50 (close)" + data_mode_suffix())
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("VIX Range Check")
    n_hi = int((vix["close"] > 60).sum())
    n_lo = int((vix["close"] < 8).sum())
    n_missing = int(vix["close"].isna().sum())
    st.markdown(
        f"- VIX > 60 (extreme): **{n_hi}** rows\n"
        f"- VIX < 8 (implausible): **{n_lo}** rows\n"
        f"- Missing close: **{n_missing}** rows"
    )

    st.subheader("Options Bhavcopy Sample")
    st.dataframe(opts.head(20), use_container_width=True)

    st.subheader("Options Date Range")
    if "date" in opts.columns:
        date_col = pd.to_datetime(opts["date"])
        st.markdown(
            f"**From:** {date_col.min().date()}  →  **To:** {date_col.max().date()}"
        )
    if "option_type" in opts.columns:
        st.markdown(f"**Put/Call split:** {opts['option_type'].value_counts().to_dict()}")


# ---------------------------------------------------------------------------
# Tab 1 — VRP Distribution
# ---------------------------------------------------------------------------
def tab_vrp_distribution():
    st.header("📊 VRP Distribution")
    show_synthetic_banner()

    summary = load_summary()
    vrp_stats = summary.get("vrp_stats", {})
    hac = summary.get("hac_regression", {})

    if not vrp_stats:
        st.warning("summary.json missing or empty. Run `python -m vrp.pipeline` first.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Mean VRP (variance pts)", f"{vrp_stats.get('mean_variance', 0):.4f}")
    col2.metric("% Days VRP > 0", f"{vrp_stats.get('pct_positive', 0):.1f}%")
    col3.metric("Skewness", f"{vrp_stats.get('skewness', 0):.3f}")
    col4.metric("Kurt (excess)", f"{vrp_stats.get('kurtosis', 0):.3f}")

    # VRP distribution PNG
    img = load_png("vrp_distribution.png")
    if img:
        st.image(img, caption="VRP Distribution" + data_mode_suffix(),
                 use_container_width=True)
    else:
        st.info("vrp_distribution.png not found in reports/.")

    # Autocorrelation table
    st.subheader("Autocorrelations")
    ac_df = pd.DataFrame({
        "Lag (days)": [1, 5, 21],
        "Autocorr": [
            vrp_stats.get("autocorr_lag1", float("nan")),
            vrp_stats.get("autocorr_lag5", float("nan")),
            vrp_stats.get("autocorr_lag21", float("nan")),
        ],
    })
    st.dataframe(ac_df.set_index("Lag (days)").round(4), use_container_width=True)

    # Mincer-Zarnowitz
    st.subheader("Mincer-Zarnowitz Regression (VIX² → Realised Variance, HAC SE)")
    st.markdown(
        f"""
| Parameter | Estimate | SE (HAC) | t | p |
|-----------|----------|----------|---|---|
| α (intercept) | {hac.get('alpha', 'n/a'):.5f} | {hac.get('se_alpha', 'n/a'):.5f} | {hac.get('t_alpha', 'n/a'):.3f} | {hac.get('p_alpha', 'n/a'):.4f} |
| β (VIX²) | {hac.get('beta', 'n/a'):.5f} | {hac.get('se_beta', 'n/a'):.5f} | {hac.get('t_beta', 'n/a'):.3f} | {hac.get('p_beta', 'n/a'):.2e} |

R² = **{hac.get('r_squared', 0):.4f}** | n = **{hac.get('n_obs', 0):,}** | HAC lags = **{hac.get('hac_lags', 0)}**

Null (α=0, β=1): F = {hac.get('wald_f_stat', 'n/a'):.3f}, p = {hac.get('wald_p_value', 'n/a'):.2e}
→ Null rejected at 5%: **{hac.get('unbiased_null_rejected_at_5pct', 'n/a')}**
        """
    )

    if is_synthetic_mode():
        st.caption("SYNTHETIC — all market data and premiums are simulated.")
    elif load_summary().get("data_mode") == "simulated_bs":
        st.caption("SIMULATED PREMIUMS - not NSE prices. VIX and Nifty inputs are real.")


# ---------------------------------------------------------------------------
# Tab 2 — Strategy Builder
# ---------------------------------------------------------------------------
def tab_strategy_builder():
    st.header("🔧 Strategy Builder")
    show_synthetic_banner()
    st.info(
        "Select parameters below and click **Run Strategy** to compute live P&L on the loaded data. "
        "This reruns the backtest engine in-process (may take ~30 s on synthetic data)."
    )

    with st.form("strategy_form"):
        col1, col2 = st.columns(2)
        with col1:
            rule = st.selectbox("Entry Rule", ["always_sell", "filtered", "vix_scaled"])
            strategy_type = st.selectbox("Strategy", ["straddle", "condor"])
            zscore_threshold = st.slider("VIX Z-score threshold (filtered rule)", 0.0, 3.0, 0.5, 0.1)
            pred_vrp_threshold = st.slider("Predicted VRP threshold (filtered rule)", -0.01, 0.05, 0.005, 0.001)
        with col2:
            condor_k = st.slider("Condor k (sigma)", 0.5, 2.5, 1.0, 0.25)
            condor_wings = st.slider("Condor wing distance (sigma)", 0.25, 2.0, 1.0, 0.25)
            slippage_ticks = st.slider("Slippage (ticks)", 0, 20, 2, 1)
            base_lots = st.number_input("Base lots", 1, 20, 1)

        st.markdown("---")
        col3, col4 = st.columns(2)
        with col3:
            brokerage = st.number_input("Brokerage per order (₹)", 0.0, 100.0, 20.0, 5.0)
        with col4:
            capital = st.number_input("Fixed capital (₹)", 100_000, 10_000_000, 625_000, 50_000)

        submitted = st.form_submit_button("▶ Run Strategy")

    if submitted:
        with st.spinner("Running backtest…"):
            try:
                _run_live_strategy(
                    rule=rule,
                    strategy_type=strategy_type,
                    zscore_threshold=zscore_threshold,
                    pred_vrp_threshold=pred_vrp_threshold,
                    condor_k=condor_k,
                    condor_wings=condor_wings,
                    slippage_ticks=slippage_ticks,
                    base_lots=base_lots,
                    brokerage=brokerage,
                    capital=capital,
                )
            except Exception as e:
                st.error(f"Backtest error: {e}")
                import traceback
                st.code(traceback.format_exc())


def _run_live_strategy(
    rule, strategy_type, zscore_threshold, pred_vrp_threshold,
    condor_k, condor_wings, slippage_ticks, base_lots, brokerage, capital
):
    """Run a quick in-process backtest with user-chosen params and display results."""
    import yaml
    from vrp.data.loaders import load_india_vix, load_nifty_cash
    from vrp.data.synthetic import generate_synthetic_dataset
    from vrp.data.calendar import ExpiryCalendar
    from vrp.signals.vrp import compute_realized_variance, compute_vrp
    from vrp.signals.zscore import compute_vix_zscore
    from vrp.costs.model import CostModel
    from vrp.strategies.straddle import ShortAtmStraddleStrategy
    from vrp.strategies.condor import IronCondorStrategy
    from vrp.backtest.engine import BacktestEngine
    from vrp.backtest.metrics import compute_performance_metrics

    # Load config
    with open(CONFIG_DIR / "strategy.yaml") as f:
        scfg = yaml.safe_load(f)
    with open(CONFIG_DIR / "costs.yaml") as f:
        ccfg = yaml.safe_load(f)
    with open(CONFIG_DIR / "data.yaml") as f:
        dcfg = yaml.safe_load(f)

    # Patch user params into cost schedule
    for period in ccfg.get("cost_schedules", []):
        period["brokerage_per_order_inr"] = brokerage
        period["slippage_ticks"] = slippage_ticks

    # Load data
    vix = pd.read_parquet(DATA_PROC / "vix.parquet")
    cash = pd.read_parquet(DATA_PROC / "cash.parquet")
    opts = pd.read_parquet(DATA_PROC / "options.parquet")

    calendar = ExpiryCalendar.from_bhavcopy(opts, dcfg)

    rv = compute_realized_variance(cash, window_days=scfg.get("rv_window_calendar_days", 30))
    vrp_series = compute_vrp(vix, rv)
    zscore = compute_vix_zscore(vix, window=scfg.get("zscore_window_days", 252))

    cost_model = CostModel(ccfg)

    if strategy_type == "straddle":
        strat = ShortAtmStraddleStrategy(scfg, dcfg, cost_model)
    else:
        custom_scfg = dict(scfg)
        custom_scfg["condor_k"] = condor_k
        custom_scfg["condor_wing_sigma"] = condor_wings
        strat = IronCondorStrategy(custom_scfg, dcfg, cost_model)

    engine = BacktestEngine(
        strategy=strat,
        calendar=calendar,
        vix=vix,
        cash=cash,
        options=opts,
        vrp_series=vrp_series,
        zscore_series=zscore,
        pred_vrp_series=None,
        config=scfg,
        capital=capital,
        base_lots=base_lots,
    )

    result = engine.run_backtest(rule=rule, zscore_min=zscore_threshold,
                                 pred_vrp_min=pred_vrp_threshold)
    trades_df = result.get("trades", pd.DataFrame())
    metrics = compute_performance_metrics(trades_df, capital=capital)

    if trades_df.empty:
        st.warning("No trades were executed with these parameters.")
        return

    # Display metrics
    st.success("✅ Backtest complete")
    mc = st.columns(4)
    mc[0].metric("Trades executed", f"{len(trades_df):,}")
    mc[1].metric("Ann. Net Return", f"{metrics.get('ann_net_return_pct', 0):.2f}%")
    mc[2].metric("Net Sharpe", f"{metrics.get('sharpe_net', 0):.3f}")
    mc[3].metric("Max Drawdown", f"{metrics.get('max_drawdown_pct', 0):.2f}%")

    # Equity curve
    if "cum_net_pnl" in trades_df.columns:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(trades_df["cum_net_pnl"], lw=1.5, label="Cumulative Net P&L (₹)")
        ax.axhline(0, color="grey", lw=0.8, linestyle="--")
        ax.set_title(
            f"Equity curve: {rule}/{strategy_type}" +
            data_mode_suffix()
        )
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{x:,.0f}"))
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Trade Log")
    st.dataframe(trades_df.round(2), use_container_width=True)
    csv_data = trades_df.to_csv(index=False).encode()
    st.download_button("⬇ Download trades CSV", csv_data,
                       file_name=f"trades_{rule}_{strategy_type}.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# Tab 3 — Equity Curve & Drawdown
# ---------------------------------------------------------------------------
def tab_equity_drawdown():
    st.header("📈 Equity Curve & Drawdown")
    show_synthetic_banner()

    eq_img = load_png("equity_curves.png")
    dd_img = load_png("drawdowns.png")

    if eq_img:
        st.image(eq_img, caption="Equity Curves (gross vs net)" + data_mode_suffix(), use_container_width=True)
    else:
        st.info("equity_curves.png not found. Run `python -m vrp.pipeline`.")

    if dd_img:
        st.image(dd_img, caption="Drawdowns" + data_mode_suffix(), use_container_width=True)
    else:
        st.info("drawdowns.png not found.")

    st.subheader("Strategy Performance Comparison")
    df = load_csv("strategy_comparison.csv")
    if not df.empty:
        index_column = "Strategy / Rule" if "Strategy / Rule" in df.columns else df.columns[0]
        st.dataframe(df.set_index(index_column).round(3), use_container_width=True)
    else:
        st.info("strategy_comparison.csv not found.")

    st.subheader("Tail-Loss Trades")
    summary = load_summary()
    regime = load_csv("regime_breakdown.csv")
    if not regime.empty:
        covid_row = regime[regime["Regime"].str.contains("COVID", na=False)]
        if not covid_row.empty:
            st.markdown("**COVID-19 regime (Feb–Jun 2020) summary:**")
            st.dataframe(covid_row.round(3), use_container_width=True)

    trades = load_csv("trades_always_sell.csv")
    if not trades.empty and "net_pnl" in trades.columns:
        worst = trades.nsmallest(5, "net_pnl")[["entry_date", "expiry_date", "net_pnl",
                                                  "gross_pnl", "total_costs"]]
        st.markdown("**5 worst trades (always_sell straddle):**")
        st.dataframe(worst.round(2), use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 4 — Walk-Forward Folds
# ---------------------------------------------------------------------------
def tab_walkforward():
    st.header("🔄 Walk-Forward Folds")
    show_synthetic_banner()

    df = load_csv("walkforward_folds.csv")
    if df.empty:
        st.info("walkforward_folds.csv not found.")
        return

    st.dataframe(df.set_index("Fold").round(3), use_container_width=True)

    # Plot IS vs OOS Sharpe
    fig, ax = plt.subplots(figsize=(8, 4))
    folds = df["Fold"].astype(str)
    x = np.arange(len(folds))
    w = 0.35
    ax.bar(x - w / 2, df["In-Sample Sharpe"], w, label="In-Sample", color="steelblue", alpha=0.8)
    ax.bar(x + w / 2, df["Out-of-Sample Sharpe"], w, label="Out-of-Sample", color="tomato", alpha=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f}" for f in folds])
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Walk-Forward Sharpe: In-Sample vs Out-of-Sample" + data_mode_suffix())
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        "> **Note:** IS Sharpe > OOS Sharpe in all folds is consistent with overfitting on the "
        "train window (and also with the strategy losing money OOS on synthetic data). "
        "This is the expected honest result — no selective reporting."
    )


# ---------------------------------------------------------------------------
# Tab 5 — Significance
# ---------------------------------------------------------------------------
def tab_significance():
    st.header("🔬 Statistical Significance")
    show_synthetic_banner()

    summary = load_summary()
    if not summary:
        st.info("summary.json missing.")
        return

    spa_as = summary.get("spa_vs_always_sell", {})
    spa_cash = summary.get("spa_vs_cash", {})
    dsr = summary.get("deflated_sharpe", {})
    bs_as = summary.get("bootstrap_always_sell", {})
    bs_filt = summary.get("bootstrap_filtered", {})

    st.subheader("Hansen's SPA Test")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Benchmark: always_sell straddle**")
        st.markdown(
            f"- Candidates: {spa_as.get('candidate_names', [])}\n"
            f"- Observations: {spa_as.get('n_obs', 0)}\n"
            f"- p-value (consistent): **{spa_as.get('pvalue_consistent', 'n/a'):.3f}**\n"
            f"- p-value (lower): {spa_as.get('pvalue_lower', 'n/a'):.3f}\n"
            f"- Benchmark inferior at 5%: **{spa_as.get('benchmark_inferior_at_5pct', 'n/a')}**"
        )
    with col2:
        st.markdown("**Benchmark: cash (zero return)**")
        st.markdown(
            f"- Candidates: {spa_cash.get('candidate_names', [])}\n"
            f"- Observations: {spa_cash.get('n_obs', 0)}\n"
            f"- p-value (consistent): **{spa_cash.get('pvalue_consistent', 'n/a'):.3f}**\n"
            f"- p-value (lower): {spa_cash.get('pvalue_lower', 'n/a'):.3f}\n"
            f"- Benchmark inferior at 5%: **{spa_cash.get('benchmark_inferior_at_5pct', 'n/a')}**"
        )

    st.subheader("Probabilistic & Deflated Sharpe Ratio")
    st.markdown(
        f"- Best Sharpe observed: **{dsr.get('best_sharpe', 'n/a'):.4f}**\n"
        f"- Expected max null SR (over {dsr.get('total_evaluated_configs', 0)} configs): "
        f"**{dsr.get('expected_max_null_sr', 'n/a'):.4f}**\n"
        f"- **Deflated Sharpe Ratio (DSR): {dsr.get('dsr', 'n/a'):.4f}**\n"
        f"  - DSR < 0.5 → no statistical evidence of genuine skill at this sample size"
    )

    st.subheader("Bootstrap Confidence Intervals (95%, Stationary Block)")
    ci_df = pd.DataFrame([
        {
            "Rule": "always_sell",
            "Sharpe point": bs_as.get("sharpe_point", float("nan")),
            "Sharpe CI lower": bs_as.get("sharpe_ci_lower", float("nan")),
            "Sharpe CI upper": bs_as.get("sharpe_ci_upper", float("nan")),
            "Mean monthly ret CI lower": bs_as.get("mean_ret_ci_lower", float("nan")),
            "Mean monthly ret CI upper": bs_as.get("mean_ret_ci_upper", float("nan")),
        },
        {
            "Rule": "filtered",
            "Sharpe point": bs_filt.get("sharpe_point", float("nan")),
            "Sharpe CI lower": bs_filt.get("sharpe_ci_lower", float("nan")),
            "Sharpe CI upper": bs_filt.get("sharpe_ci_upper", float("nan")),
            "Mean monthly ret CI lower": bs_filt.get("mean_ret_ci_lower", float("nan")),
            "Mean monthly ret CI upper": bs_filt.get("mean_ret_ci_upper", float("nan")),
        },
    ])
    st.dataframe(ci_df.set_index("Rule").round(4), use_container_width=True)

    st.info(
        "All CIs straddle zero — consistent with no statistically distinguishable edge "
        "on this sample size. See RESULTS.md for the full discussion."
    )

    st.subheader("Slippage Sweep")
    df = load_csv("slippage_sweep.csv")
    if not df.empty:
        st.dataframe(df.round(3), use_container_width=True)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(df["Slippage (INR pts)"], df["Ann. Net Return (%)"], marker="o", color="tomato")
        ax.axhline(0, color="k", lw=0.8, linestyle="--")
        ax.set_xlabel("Slippage per leg (₹ pts)")
        ax.set_ylabel("Ann. Net Return (%)")
        ax.set_title("Edge vs Slippage" + data_mode_suffix())
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Tab 6 — Regime Table
# ---------------------------------------------------------------------------
def tab_regimes():
    st.header("🗓️ Regime Analysis")
    show_synthetic_banner()

    img = load_png("regime_bars.png")
    if img:
        st.image(img, caption="Regime Performance Bars" + data_mode_suffix(), use_container_width=True)

    df = load_csv("regime_breakdown.csv")
    if df.empty:
        st.info("regime_breakdown.csv not found.")
        return

    # Colour-code Net Sharpe column
    def colour_sharpe(val):
        try:
            v = float(val)
            color = "green" if v > 0 else "red"
            return f"color: {color}"
        except Exception:
            return ""

    st.subheader("Regime Breakdown Table")
    display_cols = [c for c in df.columns if c != "Tail Losses"]
    styled = df[display_cols].style.map(colour_sharpe, subset=["Net Sharpe"])
    st.dataframe(styled, use_container_width=True)

    st.markdown(
        "> **COVID-19 regime** shows the worst drawdown — consistent with a short-vol "
        "strategy's left-tail exposure. Pre-2020 was the only profitable regime in this "
        "simulation, confirming the well-known dependence of VRP strategies on the vol environment."
    )
    if is_synthetic_mode():
        st.caption("SYNTHETIC — regime boundaries and performance figures use simulated data.")
    elif load_summary().get("data_mode") == "simulated_bs":
        st.caption("SIMULATED PREMIUMS - not NSE prices. VIX and Nifty inputs are real.")


# ---------------------------------------------------------------------------
# Tab 7 — Trade Log
# ---------------------------------------------------------------------------
def tab_trade_log():
    st.header("📄 Trade Log")
    show_synthetic_banner()

    rule_choice = st.selectbox(
        "Select rule", ["always_sell", "filtered"], key="trade_log_rule"
    )
    fname = f"trades_{rule_choice}.csv"
    df = load_csv(fname)
    if df.empty:
        st.info(f"{fname} not found in reports/.")
        return

    # Filters
    col1, col2 = st.columns(2)
    with col1:
        if "entry_date" in df.columns:
            df["entry_date"] = pd.to_datetime(df["entry_date"])
            min_date = df["entry_date"].min().date()
            max_date = df["entry_date"].max().date()
            date_range = st.date_input(
                "Date range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )
            if len(date_range) == 2:
                df = df[
                    (df["entry_date"].dt.date >= date_range[0]) &
                    (df["entry_date"].dt.date <= date_range[1])
                ]
    with col2:
        if "net_pnl" in df.columns:
            pnl_filter = st.radio("Show", ["All", "Winners only", "Losers only"])
            if pnl_filter == "Winners only":
                df = df[df["net_pnl"] > 0]
            elif pnl_filter == "Losers only":
                df = df[df["net_pnl"] < 0]

    st.markdown(f"**{len(df)} trades shown**")
    st.dataframe(df.round(2), use_container_width=True)

    csv_bytes = df.to_csv(index=False).encode()
    st.download_button(
        f"⬇ Download {fname}",
        csv_bytes,
        file_name=fname,
        mime="text/csv",
    )

    if "net_pnl" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 3))
        colors = ["green" if p > 0 else "red" for p in df["net_pnl"]]
        ax.bar(range(len(df)), df["net_pnl"], color=colors, alpha=0.7, width=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Net P&L (₹)")
        ax.set_title(f"Trade P&L: {rule_choice}" + data_mode_suffix())
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    sidebar()
    show_synthetic_banner()

    tabs = st.tabs([
        "📋 Data Health",
        "📊 VRP Distribution",
        "🔧 Strategy Builder",
        "📈 Equity & Drawdown",
        "🔄 Walk-Forward",
        "🔬 Significance",
        "🗓️ Regimes",
        "📄 Trade Log",
    ])

    with tabs[0]:
        tab_data_health()
    with tabs[1]:
        tab_vrp_distribution()
    with tabs[2]:
        tab_strategy_builder()
    with tabs[3]:
        tab_equity_drawdown()
    with tabs[4]:
        tab_walkforward()
    with tabs[5]:
        tab_significance()
    with tabs[6]:
        tab_regimes()
    with tabs[7]:
        tab_trade_log()


if __name__ == "__main__":
    main()

