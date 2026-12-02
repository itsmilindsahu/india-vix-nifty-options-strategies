"""Tests for regime segmentation, LaTeX generation, and report figures."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib.dates import date2num

from vrp.reports.figures import (
    plot_drawdowns,
    plot_equity_curves,
    plot_regime_bars,
    plot_strategy_comparison,
    plot_strategy_cost_curves,
    plot_variance_comparison,
    plot_vix_regimes,
    plot_vrp_distribution,
    plot_vrp_timeseries,
    plot_walkforward_sharpe,
)
from vrp.reports.tables import (
    assign_regime,
    build_comparison_row,
    compute_regime_table,
    export_dataframe_to_latex,
)


def test_assign_regime():
    assert assign_regime("2019-12-15") == "1. Pre-2020"
    assert assign_regime("2020-03-20") == "2. COVID-19 (Feb-Jun 2020)"
    assert assign_regime("2022-05-10") == "3. 2021-2024 Post-COVID"
    assert assign_regime("2024-11-01") == "4. Post-SEBI Reforms (Oct 2024+)"


def test_regime_table_and_latex():
    dates = pd.date_range("2020-01-01", periods=12, freq="30D")
    mock_trades = pd.DataFrame({
        "cycle_id": [f"2020-{i:02d}" for i in range(1, 13)],
        "entry_date": dates,
        "skipped": [False] * 12,
        "return_on_margin": [0.02, -0.08, 0.03, 0.01, 0.02, -0.01, 0.02, 0.03, -0.02, 0.01, 0.02, 0.01],
        "return_on_capital": [0.002, -0.008, 0.003, 0.001, 0.002, -0.001, 0.002, 0.003, -0.002, 0.001, 0.002, 0.001],
        "net_pnl": [10000, -40000, 15000, 5000, 10000, -5000, 10000, 15000, -10000, 5000, 10000, 5000],
        "gross_pnl": [11000, -39000, 16000, 6000, 11000, -4000, 11000, 16000, -9000, 6000, 11000, 6000],
        "total_costs": [1000] * 12,
        "margin_required": [500000] * 12,
    })

    regime_df = compute_regime_table(mock_trades)
    assert not regime_df.empty
    assert "Regime" in regime_df.columns
    assert "Full Period" in regime_df["Regime"].values

    latex_str = export_dataframe_to_latex(regime_df)
    assert "\\begin{table}" in latex_str
    assert "Full Period" in latex_str


def test_comparison_row_reports_gross_and_net_fixed_capital_metrics():
    trades = pd.DataFrame({
        "skipped": [False, False, True],
        "gross_pnl": [100.0, -50.0, 0.0],
        "net_pnl": [90.0, -60.0, 0.0],
        "total_costs": [10.0, 10.0, 0.0],
        "return_on_capital": [0.09, -0.06, 0.0],
    })

    row = build_comparison_row("sample", trades, fixed_capital=1000.0)

    assert row["Executed Trades"] == 2
    assert row["Skipped Trades"] == 1
    assert row["Gross Win Rate (%)"] == 50.0
    assert row["Net Win Rate (%)"] == 50.0
    assert "Gross Ann. Return (%)" in row
    assert "Net Volatility (%)" in row
    assert "Gross Sharpe" in row
    assert "Net Max DD (%)" in row


def test_figures_generation_and_watermark(tmp_path):
    vrp_df = pd.DataFrame({
        "vrp": np.random.normal(0.005, 0.02, 100),
    })
    fig1 = plot_vrp_distribution(vrp_df, save_path=tmp_path / "vrp.png", is_synthetic=True)
    assert (tmp_path / "vrp.png").exists()

    regime_df = pd.DataFrame({
        "Regime": ["Pre-2020", "COVID", "Post-COVID"],
        "Ann. Net Return (%)": [12.5, -18.2, 14.1],
        "Net Sharpe": [1.2, -0.8, 1.4],
    })
    fig2 = plot_regime_bars(regime_df, save_path=tmp_path / "regimes.png", is_synthetic=True)
    assert (tmp_path / "regimes.png").exists()

    trade = pd.DataFrame({
        "entry_date": pd.to_datetime(["2024-01-01", "2024-02-01"]),
        "return_on_margin": [0.50, -0.50],
        "return_on_capital": [0.01, -0.02],
        "gross_return_on_capital": [0.02, -0.01],
    })
    equity_fig = plot_equity_curves({"filtered": trade})
    net_line = next(line for line in equity_fig.axes[0].lines if line.get_label() == "filtered (Net)")
    np.testing.assert_allclose(net_line.get_ydata(), [1.01, 1.01 * 0.98])


def test_vix_regime_spans_are_bounded_by_observed_dates():
    vix = pd.DataFrame({
        "date": pd.to_datetime(["2023-01-01", "2024-01-01", "2025-01-01"]),
        "close": [14.0, 18.0, 16.0],
    })

    fig = plot_vix_regimes(vix, data_mode="simulated_bs")

    left, right = fig.axes[0].get_xlim()
    assert date2num(pd.Timestamp("2000-01-01")) < left
    assert right < date2num(pd.Timestamp("2030-01-01"))
    assert "SIMULATED PREMIUMS - not NSE prices" in fig.axes[0].get_title()


def test_new_report_figures_save_mode_labelled_pngs_at_200dpi(tmp_path):
    dates = pd.date_range("2022-01-01", periods=100, freq="D")
    vrp = pd.DataFrame({
        "date": dates,
        "vrp": np.linspace(-0.02, 0.03, len(dates)),
        "implied_var": np.linspace(0.01, 0.04, len(dates)),
        "rv_forward": np.linspace(0.02, 0.03, len(dates)),
    })
    vix = pd.DataFrame({"date": dates, "close": np.linspace(12, 24, len(dates))})
    trade = pd.DataFrame({
        "entry_date": dates[:3],
        "gross_return_on_capital": [0.01, -0.02, 0.03],
        "return_on_capital": [0.005, -0.025, 0.02],
    })
    folds = pd.DataFrame({
        "Fold": [1, 2],
        "In-Sample Sharpe": [0.4, 0.6],
        "Out-of-Sample Sharpe": [-0.2, 0.1],
    })
    mode = "simulated_bs"
    outputs = [
        plot_vix_regimes(vix, tmp_path / "vix.png", data_mode=mode),
        plot_variance_comparison(vrp, tmp_path / "variance.png", data_mode=mode),
        plot_vrp_timeseries(vrp, tmp_path / "vrp.png", data_mode=mode),
        plot_strategy_cost_curves({"always_sell": trade}, tmp_path / "costs.png", data_mode=mode),
        plot_walkforward_sharpe(folds, -0.3, tmp_path / "walkforward.png", data_mode=mode),
    ]

    for figure in outputs:
        title = (
            figure._suptitle.get_text()
            if figure._suptitle
            else " ".join(axis.get_title() for axis in figure.axes)
        )
        assert "SIMULATED PREMIUMS - not NSE prices" in title
        for axis in figure.axes:
            assert axis.figure.dpi == 200
    assert all((tmp_path / name).exists() for name in [
        "vix.png", "variance.png", "vrp.png", "costs.png", "walkforward.png",
    ])


def test_strategy_comparison_figure_includes_mode_and_fixed_capital_metrics(tmp_path):
    comparison = pd.DataFrame({
        "Strategy / Rule": ["Straddle", "Cash"],
        "Gross Ann. Return (%)": [1.2, 0.0],
        "Net Ann. Return (%)": [0.8, 0.0],
        "Gross Max DD (%)": [-4.0, 0.0],
        "Net Max DD (%)": [-4.5, 0.0],
    })

    fig = plot_strategy_comparison(
        comparison,
        save_path=tmp_path / "comparison.png",
        data_mode="simulated_bs",
    )

    assert "SIMULATED PREMIUMS - not NSE prices" in fig._suptitle.get_text()
    assert fig.dpi == 200
    assert (tmp_path / "comparison.png").exists()

