"""Chronological experiments for alternative Core 1 short-straddle entry filters."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vrp.backtest.engine import BacktestEngine
from vrp.backtest.metrics import compute_performance_metrics
from vrp.costs.model import CostModel
from vrp.data.calendar import ExpiryCalendar
from vrp.data.modes import get_data_mode_label
from vrp.experiments.animations import generate_animations
from vrp.signals.predict import build_signal_features
from vrp.signals.vrp import compute_vrp
from vrp.stats.bootstrap import (
    bootstrap_paired_sharpe_diff_ci,
    bootstrap_sharpe_and_pnl_ci,
)
from vrp.stats.concentration import compute_concentration_tables

LOGGER = logging.getLogger(__name__)
CAPITAL_INR = 5_000_000.0
ANNUALIZATION = 12.0
HELD_OUT_MONTHS = 24
MIN_TRAIN_MONTHS = 36
WF_STEP_MONTHS = 12
COMBINED_RIDGE_ALPHA = 10.0


def _premium_provenance(data_mode: str) -> str:
    get_data_mode_label(data_mode)
    return {
        "real_options": "NSE historical option bhavcopy settlement prices; settlements are not guaranteed fills",
        "simulated_bs": "Black-Scholes simulated premiums; not NSE historical option prices",
        "synthetic": "Synthetic market and option data",
    }[data_mode]
THRESHOLD_QUANTILES = (0.15, 0.30, 0.45, 0.60, 0.75)

FILTER_SIGNALS = {
    "New: direct VRP prediction": "predicted_vrp",
    "New: implied-realised spread": "implied_realized_spread",
    "New: VIX momentum 5d": "vix_momentum_5d_favorable",
    "New: VIX momentum 10d": "vix_momentum_10d_favorable",
    "New: VIX momentum 21d": "vix_momentum_21d_favorable",
    "New: downside-risk filter": "downside_risk_favorable",
    "New: VIX-Nifty divergence": "vix_nifty_divergence_favorable",
    "New: combined Ridge": "combined_predicted_vrp",
}

PNL_COLUMNS = (
    "gross_entry_cash",
    "gross_exit_cash",
    "gross_pnl",
    "brokerage",
    "stt",
    "exchange_fee",
    "sebi_fee",
    "stamp_duty",
    "gst",
    "slippage",
    "total_costs",
    "net_pnl",
    "margin_required",
    "return_on_margin",
    "return_on_capital",
    "gross_return_on_capital",
    "num_lots",
    "total_qty",
)


def _past_zscore(series: pd.Series, window: int = 252, minimum: int = 60) -> pd.Series:
    rolling = series.rolling(window=window, min_periods=minimum)
    return (series - rolling.mean()) / rolling.std().replace(0.0, np.nan)


def _asymmetric_vix_residual(
    index_returns: np.ndarray,
    vix_returns: np.ndarray,
    window: int = 252,
    minimum: int = 120,
) -> np.ndarray:
    """Return one-step-ahead residuals from a rolling asymmetric regression."""
    residuals = np.full(len(index_returns), np.nan)
    for i in range(minimum, len(index_returns)):
        start = max(0, i - window)
        prior_x = index_returns[start:i]
        prior_y = vix_returns[start:i]
        valid = np.isfinite(prior_x) & np.isfinite(prior_y)
        if int(valid.sum()) < minimum:
            continue
        x = prior_x[valid]
        design = np.column_stack((np.ones(len(x)), np.minimum(x, 0.0), np.maximum(x, 0.0)))
        coefficients, *_ = np.linalg.lstsq(design, prior_y[valid], rcond=None)
        current_design = np.array(
            [1.0, min(index_returns[i], 0.0), max(index_returns[i], 0.0)]
        )
        residuals[i] = vix_returns[i] - float(current_design @ coefficients)
    return residuals


def _asymmetric_vix_residual_fade(
    index_returns: np.ndarray,
    vix_returns: np.ndarray,
    lagged_vix: np.ndarray,
    window: int = 252,
    minimum: int = 120,
) -> np.ndarray:
    """Regression residual with lagged VIX and asymmetric Nifty downside/upside terms."""
    residuals = np.full(len(index_returns), np.nan)
    for i in range(minimum, len(index_returns)):
        start = max(0, i - window)
        prior_x = np.asarray(index_returns[start:i], dtype=float)
        prior_vix = np.asarray(lagged_vix[start:i], dtype=float)
        prior_y = np.asarray(vix_returns[start:i], dtype=float)
        valid = np.isfinite(prior_x) & np.isfinite(prior_vix) & np.isfinite(prior_y)
        if valid.sum() < 60:
            continue
        x = prior_x[valid]
        design = np.column_stack((
            np.ones(len(x)),
            prior_vix[valid],
            np.minimum(x, 0.0),
            np.maximum(x, 0.0),
        ))
        coefficients, *_ = np.linalg.lstsq(design, prior_y[valid], rcond=None)
        current = np.array([
            1.0,
            lagged_vix[i],
            min(index_returns[i], 0.0),
            max(index_returns[i], 0.0),
        ])
        if np.isfinite(current).all():
            residuals[i] = vix_returns[i] - float(current @ coefficients)
    return residuals


def build_filter_features(cash_df: pd.DataFrame, vix_df: pd.DataFrame) -> pd.DataFrame:
    """Build entry-date signals using only market observations available by that date."""
    frame = pd.merge(
        cash_df[["date", "close"]].rename(columns={"close": "nifty_close"}),
        vix_df[["date", "close"]].rename(columns={"close": "vix_close"}),
        on="date",
        how="inner",
    ).sort_values("date").reset_index(drop=True)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["nifty_log_return"] = np.log(frame["nifty_close"] / frame["nifty_close"].shift(1))
    frame["vix_log_return"] = np.log(frame["vix_close"] / frame["vix_close"].shift(1))
    frame["vix_level"] = frame["vix_close"]

    original_features = build_signal_features(cash_df, vix_df)
    frame = frame.merge(original_features[["date", "vix_zscore", "trailing_rv_21d"]], on="date")
    frame["implied_realized_spread"] = (frame["vix_close"] / 100.0) ** 2 - frame["trailing_rv_21d"]

    for horizon in (5, 10, 21):
        momentum = frame["vix_close"].pct_change(horizon)
        frame[f"vix_momentum_{horizon}d_favorable"] = -momentum

    negative_returns = frame["nifty_log_return"].clip(upper=0.0)
    frame["downside_rv_21d"] = (
        negative_returns.pow(2).rolling(21, min_periods=21).sum() * (252.0 / 21.0)
    )
    frame["negative_nifty_return_21d"] = -frame["nifty_log_return"].rolling(
        21, min_periods=21
    ).sum()
    frame["downside_risk_favorable"] = (
        -_past_zscore(frame["downside_rv_21d"])
        - _past_zscore(frame["negative_nifty_return_21d"])
    )

    residual = _asymmetric_vix_residual(
        frame["nifty_log_return"].to_numpy(dtype=float),
        frame["vix_log_return"].to_numpy(dtype=float),
    )
    frame["vix_nifty_asymmetric_residual"] = residual
    residual_std = pd.Series(residual).shift(1).rolling(252, min_periods=60).std()
    frame["vix_nifty_divergence_favorable"] = -pd.Series(residual) / residual_std
    fade_residual = _asymmetric_vix_residual_fade(
        frame["nifty_log_return"].to_numpy(dtype=float),
        frame["vix_log_return"].to_numpy(dtype=float),
        frame["vix_close"].shift(1).to_numpy(dtype=float),
    )
    frame["vix_nifty_divergence_fade_residual"] = fade_residual
    fade_residual_std = (
        pd.Series(fade_residual).shift(1).rolling(252, min_periods=60).std()
    )
    frame["vix_nifty_divergence_fade"] = pd.Series(fade_residual) / fade_residual_std
    return frame


def _combined_predictions(cycles: pd.DataFrame) -> pd.Series:
    """Expanding Ridge forecasts with only fully matured 30-calendar-day labels."""
    features = [
        "predicted_vrp",
        "implied_realized_spread",
        "vix_zscore",
        "vix_momentum_5d_favorable",
        "vix_momentum_10d_favorable",
        "vix_momentum_21d_favorable",
        "downside_risk_favorable",
        "vix_nifty_divergence_favorable",
    ]
    ordered = cycles.sort_values("entry_date").reset_index(drop=True)
    predictions = np.full(len(ordered), np.nan)
    dates = pd.to_datetime(ordered["entry_date"])
    targets = pd.to_numeric(ordered["forward_vrp"], errors="coerce")
    for i, current_date in enumerate(dates):
        mature = (dates + pd.Timedelta(days=30) <= current_date) & targets.notna()
        train = ordered.loc[mature].dropna(subset=features)
        current = ordered.loc[[i], features]
        if len(train) < MIN_TRAIN_MONTHS or current.isna().any(axis=None):
            continue
        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=COMBINED_RIDGE_ALPHA),
        )
        model.fit(train[features], targets.loc[train.index])
        predictions[i] = float(model.predict(current)[0])
    return pd.Series(predictions, index=ordered.index, name="combined_predicted_vrp")


def _returns(frame: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0) / CAPITAL_INR


def _metrics(frame: pd.DataFrame, strategy: str, sample: str) -> dict:
    returns = _returns(frame)
    sheet = compute_performance_metrics(
        returns,
        pnl_series=pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0),
        gross_pnl_series=pd.to_numeric(frame["gross_pnl"], errors="coerce").fillna(0.0),
        costs_series=pd.to_numeric(frame["total_costs"], errors="coerce").fillna(0.0),
        trade_meta=frame,
        risk_free_rate=0.065,
        annualization_factor=ANNUALIZATION,
    )
    result = sheet.to_dict()
    executed = ~frame["skipped"].astype(bool)
    executed_returns = returns.loc[executed.to_numpy()]
    result["cycle_positive_rate_pct"] = result["hit_rate_pct"]
    result["hit_rate_pct"] = (
        float((executed_returns > 0).mean() * 100.0) if len(executed_returns) else 0.0
    )
    result.update(
        {
            "strategy": strategy,
            "sample": sample,
            "cycles": len(frame),
            "executed_cycles": int((~frame["skipped"].astype(bool)).sum()),
            "net_pnl_inr": float(pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0).sum()),
            "data_mode": str(frame.get("data_mode", pd.Series(["simulated_bs"])).iloc[0]),
            "premium_provenance": _premium_provenance(str(frame.get("data_mode", pd.Series(["unknown"])).iloc[0])),
        }
    )
    return result


def _apply_gate(
    baseline: pd.DataFrame,
    signal: pd.Series,
    threshold: float,
    strategy: str,
) -> pd.DataFrame:
    result = baseline.copy().reset_index(drop=True)
    values = pd.to_numeric(signal.reset_index(drop=True), errors="coerce")
    passed = values.notna() & (values >= threshold)
    result["filter_name"] = strategy
    result["signal_score"] = values
    result["selected_threshold"] = float(threshold)
    result["skipped"] = ~passed
    result["skip_reason"] = np.where(passed, "", "filter threshold not met or signal unavailable")
    for column in PNL_COLUMNS:
        if column in result:
            result.loc[~passed, column] = 0.0
    return result


def _select_threshold(train: pd.DataFrame, signal_name: str) -> tuple[float, float]:
    signal = pd.to_numeric(train[signal_name], errors="coerce")
    usable = train.loc[signal.notna()].copy()
    if len(usable) < 8:
        return float("inf"), float("-inf")
    thresholds = np.unique(
        np.quantile(signal.loc[usable.index], THRESHOLD_QUANTILES)
    )
    best_threshold = float(thresholds[0])
    best_sharpe = -np.inf
    for threshold in thresholds:
        simulated = _apply_gate(
            usable,
            usable[signal_name],
            float(threshold),
            "threshold-selection",
        )
        if int((~simulated["skipped"]).sum()) < max(8, int(np.ceil(0.25 * len(usable)))):
            continue
        score = _metrics(simulated, "threshold-selection", "development")["sharpe_ratio"]
        if score > best_sharpe:
            best_sharpe = float(score)
            best_threshold = float(threshold)
    return best_threshold, best_sharpe


def _walk_forward(
    cycles: pd.DataFrame,
    signal_name: str,
    strategy_name: str,
    min_train: int,
    step: int,
) -> tuple[list[dict], pd.DataFrame]:
    dev = cycles.loc[cycles["development"]].sort_values("entry_date").reset_index(drop=True)
    folds: list[dict] = []
    test_frames: list[pd.DataFrame] = []
    start = min_train
    fold_id = 0
    while start < len(dev):
        end = min(start + step, len(dev))
        test = dev.iloc[start:end].copy()
        cutoff = pd.to_datetime(test["entry_date"].iloc[0])
        train = dev.iloc[:start].copy()
        train = train[pd.to_datetime(train["expiry_date"]) < cutoff]
        if len(train) < min_train:
            start += 1
            continue
        threshold, train_sharpe = _select_threshold(train, signal_name)
        gated = _apply_gate(test, test[signal_name], threshold, strategy_name)
        metric = _metrics(gated, strategy_name, f"walk_forward_fold_{fold_id}")
        folds.append(
            {
                "strategy": strategy_name,
                "fold": fold_id,
                "train_start": str(pd.to_datetime(train["entry_date"].min()).date()),
                "train_end": str(pd.to_datetime(train["expiry_date"].max()).date()),
                "test_start": str(pd.to_datetime(test["entry_date"].min()).date()),
                "test_end": str(pd.to_datetime(test["expiry_date"].max()).date()),
                "training_cycles": len(train),
                "test_cycles": len(test),
                "selected_threshold": threshold,
                "development_train_sharpe": train_sharpe,
                "test_net_return_pct": metric["total_return_pct"],
                "test_sharpe": metric["sharpe_ratio"],
                "test_max_drawdown_pct": metric["max_drawdown_pct"],
                "test_win_rate_pct": metric["hit_rate_pct"],
            }
        )
        test_frames.append(gated)
        fold_id += 1
        start = end
    return folds, pd.concat(test_frames, ignore_index=True) if test_frames else pd.DataFrame()


def _holm_adjust(p_values: list[float]) -> list[float]:
    valid = [(i, p) for i, p in enumerate(p_values) if np.isfinite(p)]
    sorted_values = sorted(valid, key=lambda item: item[1])
    adjusted = [float("nan")] * len(p_values)
    running = 0.0
    total = len(sorted_values)
    for rank, (index, p_value) in enumerate(sorted_values):
        running = max(running, min(1.0, (total - rank) * p_value))
        adjusted[index] = running
    return adjusted


def _statistical_tests(
    strategies: dict[str, pd.DataFrame],
    baseline: pd.DataFrame,
    heldout: pd.DataFrame,
    bootstrap_reps: int,
) -> pd.DataFrame:
    ref = baseline[baseline["cycle_id"].isin(heldout["cycle_id"])].sort_values("cycle_id")
    rows = []
    tested = []
    for name, frame in strategies.items():
        candidate = frame[frame["cycle_id"].isin(heldout["cycle_id"])].sort_values("cycle_id")
        joined = ref[["cycle_id", "net_pnl"]].merge(
            candidate[["cycle_id", "net_pnl"]], on="cycle_id", suffixes=("_always", "_filter")
        )
        cand_rets = pd.to_numeric(joined["net_pnl_filter"], errors="coerce").fillna(0.0) / CAPITAL_INR
        ref_rets = pd.to_numeric(joined["net_pnl_always"], errors="coerce").fillna(0.0) / CAPITAL_INR
        diff = cand_rets - ref_rets
        if len(diff) < 8:
            continue
        if np.allclose(diff.to_numpy(), 0.0):
            hac_t_stat, hac_p_value = 0.0, 1.0
        else:
            hac_fit = sm.OLS(diff.to_numpy(), np.ones((len(diff), 1))).fit(
                cov_type="HAC", cov_kwds={"maxlags": min(3, len(diff) - 1)}
            )
            hac_t_stat = float(hac_fit.tvalues[0])
            hac_p_value = float(hac_fit.pvalues[0])
        bootstrap = bootstrap_sharpe_and_pnl_ci(
            diff.to_numpy(),
            pnl_series=diff.to_numpy() * CAPITAL_INR,
            reps=bootstrap_reps,
            expected_block_size=3.0,
            seed=42,
            annualization_factor=ANNUALIZATION,
        )
        sharpe_diff_ci = bootstrap_paired_sharpe_diff_ci(
            cand_rets.to_numpy(),
            ref_rets.to_numpy(),
            reps=bootstrap_reps,
            expected_block_size=3.0,
            seed=42,
            annualization_factor=ANNUALIZATION,
        )
        rows.append(
            {
                "strategy": name,
                "n_paired_cycles": len(diff),
                "mean_monthly_excess_vs_always_pp": float(diff.mean() * 100.0),
                "hac_t_stat": hac_t_stat,
                "hac_p_value": hac_p_value,
                "paired_block_bootstrap_mean_ci_low_pp": float(
                    bootstrap.get("mean_ret_ci_lower", np.nan) * 100.0
                ),
                "paired_block_bootstrap_mean_ci_high_pp": float(
                    bootstrap.get("mean_ret_ci_upper", np.nan) * 100.0
                ),
                "sharpe_diff_vs_always": float(sharpe_diff_ci.get("sharpe_diff_point", np.nan)),
                "paired_block_bootstrap_sharpe_diff_ci_low": float(
                    sharpe_diff_ci.get("sharpe_diff_ci_lower", np.nan)
                ),
                "paired_block_bootstrap_sharpe_diff_ci_high": float(
                    sharpe_diff_ci.get("sharpe_diff_ci_upper", np.nan)
                ),
                "interpretation_at_5pct": "supported" if hac_p_value < 0.05 else "not statistically supported",
            }
        )
        tested.append(hac_p_value)
    adjusted = _holm_adjust(tested)
    for row, p_adjusted in zip(rows, adjusted):
        row["holm_adjusted_p_value"] = p_adjusted
        row["holm_significant_at_5pct"] = bool(p_adjusted < 0.05) if np.isfinite(p_adjusted) else False
    return pd.DataFrame(rows)


def _regime_tables(
    strategies: dict[str, pd.DataFrame],
    vix_by_date: pd.DataFrame,
    heldout_ids: set[str],
) -> pd.DataFrame:
    rows = []
    for strategy, original in strategies.items():
        whole = original.copy()
        whole["entry_date"] = pd.to_datetime(whole["entry_date"])
        whole = whole.merge(vix_by_date, left_on="entry_date", right_on="date", how="left")
        scopes = [("full_descriptive", whole)]
        if strategy == "Core 1: original filtered (selected development thresholds)":
            scopes = [("held_out", whole[whole["cycle_id"].astype(str).isin(heldout_ids)])]
        else:
            scopes.append(
                ("held_out", whole[whole["cycle_id"].astype(str).isin(heldout_ids)])
            )
        for sample, frame in scopes:
            date = frame["entry_date"]
            regime = np.select(
                [
                    date <= pd.Timestamp("2020-01-31"),
                    (date >= pd.Timestamp("2020-02-01")) & (date <= pd.Timestamp("2020-06-30")),
                    (date >= pd.Timestamp("2020-07-01")) & (date <= pd.Timestamp("2024-09-30")),
                ],
                ["pre_covid", "covid_shock", "post_covid_pre_sebi"],
                default="post_sebi_framework",
            )
            frame = frame.copy()
            frame["date_regime"] = regime
            frame["vix_regime"] = pd.cut(
                frame["vix_close"],
                bins=[-np.inf, 15.0, 25.0, np.inf],
                labels=["low_<15", "mid_15_25", "high_>=25"],
            ).astype("string")
            for dimension in ("date_regime", "vix_regime"):
                for label, group in frame.groupby(dimension, observed=True):
                    result = _metrics(group, strategy, "regime")
                    rows.append(
                        {
                            "strategy": strategy,
                            "sample": sample,
                            "regime_type": dimension,
                            "regime": str(label),
                            "cycles": result["cycles"],
                            "executed_cycles": result["executed_cycles"],
                            "net_pnl_inr": result["net_pnl_inr"],
                            "annualized_return_pct": result["annualized_return_pct"],
                            "annualized_vol_pct": result["annualized_vol_pct"],
                            "sharpe_ratio": result["sharpe_ratio"],
                            "max_drawdown_pct": result["max_drawdown_pct"],
                            "win_rate_pct": result["hit_rate_pct"],
                            "profit_factor": result["profit_factor"],
                        }
                    )
    return pd.DataFrame(rows)


def _matched_volatility(results: dict[str, pd.DataFrame], heldout_ids: set[str]) -> pd.DataFrame:
    rows = []
    target_vol = 5.0
    for strategy, frame in results.items():
        sample = frame[frame["cycle_id"].isin(heldout_ids)].sort_values("entry_date").copy()
        actual = _metrics(sample, strategy, "held_out")
        measured_vol = float(actual["annualized_vol_pct"])
        scale = target_vol / measured_vol if measured_vol > 1e-12 else 0.0
        returns = _returns(sample) * scale
        sheet = compute_performance_metrics(
            returns,
            pnl_series=returns * CAPITAL_INR,
            gross_pnl_series=returns * CAPITAL_INR,
            costs_series=np.zeros(len(returns)),
            risk_free_rate=0.065,
            annualization_factor=ANNUALIZATION,
        )
        rows.append(
            {
                "strategy": strategy,
                "sample": "held_out",
                "target_annualized_vol_pct": target_vol,
                "unscaled_annualized_vol_pct": measured_vol,
                "posthoc_scale_factor": scale,
                "matched_vol_net_return_pct": sheet.total_return * 100.0,
                "matched_vol_sharpe": sheet.sharpe_ratio,
                "matched_vol_max_drawdown_pct": sheet.max_drawdown * 100.0,
                "interpretation": "Post-hoc risk normalization only; not a simulated position-size or margin result.",
            }
        )
    return pd.DataFrame(rows)


def _save_charts(results: dict[str, pd.DataFrame], heldout_ids: set[str], output_dir: Path, mode_label: str) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
    for name, original in results.items():
        frame = original[original["cycle_id"].isin(heldout_ids)].sort_values("entry_date")
        returns = _returns(frame)
        equity = (1.0 + returns).cumprod()
        axes[0].plot(pd.to_datetime(frame["entry_date"]), equity, label=name)
        axes[1].plot(
            pd.to_datetime(frame["entry_date"]),
            (equity / equity.cummax() - 1.0) * 100.0,
            label=name,
        )
    axes[0].set_title(f"Held-out equity curves | {mode_label}")
    axes[0].set_ylabel("Growth of fixed capital")
    axes[1].set_title("Held-out drawdowns")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Entry date")
    axes[0].legend(loc="best", fontsize=7, ncol=2)
    axes[0].grid(alpha=0.25)
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "heldout_equity_drawdowns.png", dpi=180)
    plt.close(figure)


def _save_comparison_charts(
    results: dict[str, pd.DataFrame],
    heldout_ids: set[str],
    matched: pd.DataFrame,
    output_dir: Path,
    mode_label: str,
) -> None:
    rows = []
    for name, frame in results.items():
        sample = frame[frame["cycle_id"].astype(str).isin(heldout_ids)]
        metric = _metrics(sample, name, "held_out")
        rows.append(metric)
    comparison = pd.DataFrame(rows).sort_values("sharpe_ratio")
    figure, axes = plt.subplots(1, 3, figsize=(18, 8))
    for axis, column, title, color in (
        (axes[0], "net_pnl_inr", "Held-out net P&L (INR)", "#4472C4"),
        (axes[1], "sharpe_ratio", "Held-out net Sharpe", "#70AD47"),
        (axes[2], "max_drawdown_pct", "Held-out max drawdown (%)", "#C0504D"),
    ):
        ordered = comparison.sort_values(column)
        axis.barh(ordered["strategy"], ordered[column], color=color)
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.25)
    figure.suptitle(f"Core 1 reference and Update 1 comparison | {mode_label}")
    figure.tight_layout()
    figure.savefig(output_dir / "strategy_comparison.png", dpi=180)
    plt.close(figure)

    chart = matched.sort_values("matched_vol_sharpe")
    figure, axis = plt.subplots(figsize=(12, 8))
    axis.barh(chart["strategy"], chart["matched_vol_sharpe"], color="#5B9BD5")
    axis.axvline(0.0, color="black", linewidth=0.8)
    axis.set_title(
        "Held-out Sharpe after post-hoc matching to 5% volatility | simulated premiums, not NSE prices"
    )
    axis.set_xlabel("Sharpe ratio")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "matched_volatility_comparison.png", dpi=180)
    plt.close(figure)


def run_experiments(
    root: Path,
    data_mode: str,
    bootstrap_reps: int = 1000,
    processed_dir: Path | None = None,
    reports_dir: Path | None = None,
    frozen_thresholds: dict | None = None,
    frozen_signal_thresholds: dict[str, float] | None = None,
) -> dict:
    """Run all new filters, preserve original reports, and emit the research tables."""
    root = root.resolve()
    requested_mode = data_mode
    mode_label = get_data_mode_label(requested_mode)
    premium_provenance = _premium_provenance(requested_mode)
    reports = (reports_dir or (root / "reports")).resolve()
    output = reports / "update_1"
    output.mkdir(parents=True, exist_ok=True)

    processed = (processed_dir or (root / "data" / "processed")).resolve()
    cash = pd.read_parquet(processed / "cash.parquet")
    vix = pd.read_parquet(processed / "vix.parquet")
    options = pd.read_parquet(processed / "options.parquet")
    if not {"date", "close"}.issubset(cash.columns) or not {"date", "close"}.issubset(vix.columns):
        raise ValueError("Processed inputs must contain date and close columns.")
    if options.empty:
        raise ValueError("Processed option quote data is empty.")
    premium_modes = set(options.get("premium_mode", pd.Series(dtype=str)).dropna().astype(str))
    data_mode = str(options.get("data_mode", pd.Series(["unknown"])).iloc[0])
    if data_mode != requested_mode:
        raise ValueError(
            f"Requested data mode {requested_mode!r} does not match processed options mode {data_mode!r}."
        )

    with open(root / "config" / "strategy.yaml", "r", encoding="utf-8") as file:
        strategy_config = yaml.safe_load(file)
    with open(root / "config" / "data.yaml", "r", encoding="utf-8") as file:
        data_config = yaml.safe_load(file)
    with open(reports / "summary.json", "r", encoding="utf-8") as file:
        original_summary = json.load(file)

    source_always = pd.read_csv(reports / "trades_always_sell.csv", parse_dates=["entry_date", "expiry_date"])
    source_filtered = pd.read_csv(reports / "trades_filtered.csv", parse_dates=["entry_date", "expiry_date"])
    source_scaled = pd.read_csv(reports / "trades_vix_scaled.csv", parse_dates=["entry_date", "expiry_date"])
    for name, source in (("always_sell", source_always), ("filtered", source_filtered), ("vix_scaled", source_scaled)):
        source_modes = set(source.get("data_mode", pd.Series(dtype=str)).dropna().astype(str))
        if source_modes and source_modes != {requested_mode}:
            raise ValueError(f"{name} report mode {sorted(source_modes)} does not match {requested_mode}.")
    if source_always.empty:
        raise ValueError("Original always-sell trades are required as the reference series.")
    source_always = source_always.sort_values("entry_date").reset_index(drop=True)
    heldout_months = int(strategy_config.get("walk_forward", {}).get("held_out_months", HELD_OUT_MONTHS))
    use_frozen_only = bool(frozen_signal_thresholds) or len(source_always) <= heldout_months
    if (requested_mode == "real_options" and use_frozen_only) or (
        frozen_signal_thresholds and len(source_always) <= heldout_months
    ):
        heldout_months = len(source_always)
    if len(source_always) <= heldout_months:
        if not frozen_signal_thresholds:
            raise ValueError("There are too few reference cycles to create development and held-out periods.")
    source_always["cycle_id"] = source_always["cycle_id"].astype(str)
    heldout_ids = set(source_always.tail(heldout_months)["cycle_id"])
    first_heldout_entry = pd.to_datetime(
        source_always.loc[source_always["cycle_id"].isin(heldout_ids), "entry_date"].min()
    )
    source_always["entry_date"] = pd.to_datetime(source_always["entry_date"])
    source_always["expiry_date"] = pd.to_datetime(source_always["expiry_date"])
    development_mask = (
        ~source_always["cycle_id"].isin(heldout_ids)
        & (source_always["expiry_date"] < first_heldout_entry)
    )

    daily = build_filter_features(cash, vix)
    cycle_features = source_always.merge(
        daily.drop(columns=["nifty_close", "vix_close", "nifty_log_return", "vix_log_return"]),
        left_on="entry_date",
        right_on="date",
        how="left",
        suffixes=("", "_feature"),
    )
    cycle_features["held_out"] = cycle_features["cycle_id"].isin(heldout_ids)
    cycle_features["development"] = development_mask.to_numpy()
    labels = compute_vrp(cash, vix, calendar_days=30, demean=False)[["date", "vrp"]]
    cycle_features = cycle_features.merge(
        labels.rename(columns={"date": "entry_date", "vrp": "forward_vrp"}),
        on="entry_date",
        how="left",
    )
    cycle_features["entry_date"] = pd.to_datetime(cycle_features["entry_date"])
    cycle_features["expiry_date"] = pd.to_datetime(cycle_features["expiry_date"])
    cycle_features["combined_predicted_vrp"] = _combined_predictions(cycle_features).to_numpy()

    strategies: dict[str, pd.DataFrame] = {}
    strategies["Core 1: always-sell"] = source_always.copy()
    strategies["Core 1: original fixed-threshold filtered (historical trade log)"] = source_filtered.copy()
    strategies["Core 1: original VIX-scaled"] = source_scaled.copy()

    selected_params = frozen_thresholds or original_summary.get("evaluation_split", {}).get(
        "selected_filter_thresholds", {}
    )
    configured_params = strategy_config.get("rules", {}).get("filtered", {})
    zscore_cutoff = float(configured_params.get("zscore_min", 0.5))
    ridge_cutoff = float(configured_params.get("pred_vrp_min", 0.002))
    selected_zscore_cutoff = float(selected_params.get("zscore_min", zscore_cutoff))
    selected_ridge_cutoff = float(selected_params.get("pred_vrp_min", ridge_cutoff))
    condition = strategy_config.get("rules", {}).get("filtered", {}).get("condition", "or")
    zscore = pd.to_numeric(cycle_features["vix_zscore"], errors="coerce")
    predicted = pd.to_numeric(cycle_features["predicted_vrp"], errors="coerce")
    strategies["Core 1 reference: VIX z-score only"] = _apply_gate(
        source_always, zscore, zscore_cutoff, "Core 1 reference: VIX z-score only"
    )
    strategies["Core 1 reference: Ridge VRP only"] = _apply_gate(
        source_always, predicted, ridge_cutoff, "Core 1 reference: Ridge VRP only"
    )
    signals_available = zscore.notna() & predicted.notna()
    zscore_pass = zscore > selected_zscore_cutoff
    predicted_pass = predicted > selected_ridge_cutoff
    if condition == "or":
        selected_pass = zscore_pass | predicted_pass
    elif condition == "and":
        selected_pass = zscore_pass & predicted_pass
    elif condition == "zscore_only":
        selected_pass = zscore_pass
    elif condition in {"pred_only", "vrp_only"}:
        selected_pass = predicted_pass
    else:
        raise ValueError(f"Unknown original filter condition: {condition}")
    selected_pass = selected_pass & signals_available
    selected_reference = _apply_gate(
        source_always,
        selected_pass.astype(float),
        0.5,
        "Core 1: original filtered (selected development thresholds)",
    )
    selected_reference["zscore_threshold"] = selected_zscore_cutoff
    selected_reference["predicted_vrp_threshold"] = selected_ridge_cutoff
    strategies["Core 1: original filtered (selected development thresholds)"] = selected_reference

    walk_forward_frames: dict[str, pd.DataFrame] = {}
    for name, signal_name in FILTER_SIGNALS.items():
        if requested_mode == "real_options" and use_frozen_only:
            folds, walkforward_oos = [], pd.DataFrame()
        else:
            folds, walkforward_oos = _walk_forward(
                cycle_features,
                signal_name,
                name,
                int(strategy_config.get("walk_forward", {}).get("min_train_months", MIN_TRAIN_MONTHS)),
                int(strategy_config.get("walk_forward", {}).get("step_months", WF_STEP_MONTHS)),
            )
        pd.DataFrame(folds).to_csv(output / f"walkforward_{name.lower().replace(': ', '_').replace(' ', '_').replace('-', '_')}.csv", index=False)
        walk_forward_frames[name] = walkforward_oos
        development = cycle_features.loc[cycle_features["development"]]
        if frozen_signal_thresholds and name in frozen_signal_thresholds:
            threshold, development_sharpe = float(frozen_signal_thresholds[name]), float("nan")
        elif requested_mode == "real_options" and use_frozen_only:
            raise ValueError(f"A previously frozen threshold is required for NSE signal {name!r}.")
        else:
            threshold, development_sharpe = _select_threshold(development, signal_name)
        strategies[name] = _apply_gate(
            source_always, cycle_features[signal_name], threshold, name
        )
        strategies[name]["signal_score"] = pd.to_numeric(
            cycle_features[signal_name], errors="coerce"
        ).to_numpy()
        strategies[name]["selected_threshold"] = threshold
        strategies[name]["development_selection_sharpe"] = development_sharpe

    threshold_rows = []
    for name, signal_name in FILTER_SIGNALS.items():
        frame = strategies[name]
        threshold_rows.append(
            {
                "strategy": name,
                "signal": signal_name,
                "selected_threshold": float(frame["selected_threshold"].iloc[0]),
                "development_selection_sharpe": float(
                    frame["development_selection_sharpe"].iloc[0]
                ),
                "development_cycles": int(cycle_features["development"].sum()),
                "heldout_used_for_selection": False,
            }
        )
    pd.DataFrame(threshold_rows).to_csv(
        output / "selected_thresholds.csv", index=False
    )

    # Keep the original Condor benchmark; use the same source inputs and cost/capital configuration.
    cost_model = CostModel(root / "config" / "costs.yaml")
    calendar = ExpiryCalendar(root / "config" / "data.yaml")
    engine = BacktestEngine(cost_model, calendar, strategy_config)
    condor, _ = engine.run_backtest(
        cash_df=cash,
        vix_df=vix,
        options_df=options,
        strategy_name="condor",
        rule_name="always_sell",
    )
    strategies["Core 1: iron condor"] = condor

    for frame in strategies.values():
        frame["data_mode"] = requested_mode
        frame["data_mode_label"] = mode_label

    for name, frame in strategies.items():
        filename = name.lower().replace(": ", "_").replace(" ", "_").replace("-", "_")
        frame.to_csv(output / f"trades_{filename}.csv", index=False)

    samples = []
    for name, frame in strategies.items():
        held = frame[frame["cycle_id"].astype(str).isin(heldout_ids)]
        if name == "Core 1: original fixed-threshold filtered (historical trade log)":
            samples.append(_metrics(frame, name, "original_full_report"))
            continue
        if name == "Core 1: original filtered (selected development thresholds)":
            samples.append(_metrics(held, name, "held_out"))
            continue
        if name in FILTER_SIGNALS:
            samples.append(_metrics(frame, name, "full_diagnostic_in_sample"))
            if not walk_forward_frames[name].empty:
                samples.append(_metrics(walk_forward_frames[name], name, "walk_forward_oos"))
        else:
            samples.append(_metrics(frame, name, "full_original_reference"))
        samples.append(_metrics(held, name, "held_out"))
    metrics_table = pd.DataFrame(samples)
    metrics_table.to_csv(output / "strategy_results.csv", index=False)
    metrics_table[metrics_table["sample"] == "held_out"].to_csv(
        output / "heldout_comparison.csv", index=False
    )

    test_strategy_names = [
        "Core 1: original filtered (selected development thresholds)",
        "Core 1: original VIX-scaled",
        "Core 1 reference: VIX z-score only",
        "Core 1 reference: Ridge VRP only",
        "Core 1: iron condor",
        *list(FILTER_SIGNALS),
    ]
    test_tables = _statistical_tests(
        {name: strategies[name] for name in test_strategy_names if name in strategies},
        source_always,
        source_always[source_always["cycle_id"].isin(heldout_ids)],
        bootstrap_reps,
    )
    test_tables["holm_hypothesis_count"] = len(test_tables)
    test_tables.to_csv(output / "statistical_tests.csv", index=False)

    conc_summary, conc_loo = compute_concentration_tables(
        {name: strategies[name] for name in test_strategy_names if name in strategies},
        source_always,
        heldout_ids,
    )
    conc_summary.to_csv(output / "concentration_summary.csv", index=False)
    conc_loo.to_csv(output / "leave_one_out.csv", index=False)

    regime_strategies = dict(strategies)
    selected_name = "Core 1: original filtered (selected development thresholds)"
    regime_strategies[selected_name] = strategies[selected_name][
        strategies[selected_name]["cycle_id"].astype(str).isin(heldout_ids)
    ]
    regime_table = _regime_tables(
        regime_strategies,
        vix[["date", "close"]].rename(columns={"close": "vix_close"}),
        heldout_ids,
    )
    regime_table.to_csv(output / "regime_analysis.csv", index=False)
    matched_strategies = {
        name: frame
        for name, frame in strategies.items()
        if name != "Core 1: original fixed-threshold filtered (historical trade log)"
    }
    matched = _matched_volatility(matched_strategies, heldout_ids)
    matched.to_csv(output / "matched_volatility.csv", index=False)
    chart_strategies = {
        name: frame
        for name, frame in matched_strategies.items()
        if name not in {
            "Core 1 reference: VIX z-score only",
            "Core 1 reference: Ridge VRP only",
        }
    }
    _save_charts(chart_strategies, heldout_ids, output, mode_label)
    _save_comparison_charts(chart_strategies, heldout_ids, matched, output, mode_label)

    original_full = pd.read_csv(reports / "strategy_comparison.csv")
    original_heldout = pd.read_csv(reports / "held_out_comparison.csv")
    consolidated_rows = []
    for report_name, table, sample_name in (
        ("strategy_comparison.csv", original_full, "original_report_full"),
        ("held_out_comparison.csv", original_heldout, "original_report_held_out"),
    ):
        for _, row in table.iterrows():
            strategy_label = str(row["Strategy / Rule"])
            if report_name == "strategy_comparison.csv":
                canonical_name = strategy_label
            else:
                canonical_name = strategy_label
            consolidated_rows.append(
                {
                    "strategy": canonical_name,
                    "sample": sample_name,
                    "net_pnl_inr": pd.to_numeric(row.get("Net PnL (INR)"), errors="coerce"),
                    "net_annualized_return_pct": pd.to_numeric(row.get("Net Ann. Return (%)"), errors="coerce"),
                    "net_annualized_volatility_pct": pd.to_numeric(row.get("Net Volatility (%)"), errors="coerce"),
                    "net_sharpe": pd.to_numeric(row.get("Net Sharpe"), errors="coerce"),
                    "net_max_drawdown_pct": pd.to_numeric(row.get("Net Max DD (%)"), errors="coerce"),
                    "win_rate_pct": pd.to_numeric(row.get("Net Win Rate (%)"), errors="coerce"),
                    "executed_trades": pd.to_numeric(row.get("Executed Trades"), errors="coerce"),
                    "skipped_trades": pd.to_numeric(row.get("Skipped Trades"), errors="coerce"),
                    "source": report_name,
                    "data_mode": data_mode,
                    "premium_provenance": premium_provenance,
                }
            )
    for _, row in metrics_table.iterrows():
        if row["sample"] in {"held_out", "walk_forward_oos"}:
            consolidated_rows.append(
                {
                    "strategy": row["strategy"],
                    "sample": row["sample"],
                    "net_pnl_inr": row["net_pnl_inr"],
                    "net_annualized_return_pct": row["annualized_return_pct"],
                    "net_annualized_volatility_pct": row["annualized_vol_pct"],
                    "net_sharpe": row["sharpe_ratio"],
                    "net_max_drawdown_pct": row["max_drawdown_pct"],
                    "win_rate_pct": row["hit_rate_pct"],
                    "executed_trades": row["executed_cycles"],
                    "skipped_trades": row["cycles"] - row["executed_cycles"],
                    "source": "Update 1 backtest",
                    "data_mode": data_mode,
                    "premium_provenance": premium_provenance,
                }
            )
    pd.DataFrame(consolidated_rows).to_csv(
        output / "consolidated_comparison.csv", index=False
    )
    metadata = {
        "data_mode": data_mode,
        "premium_mode": sorted(premium_modes),
        "data_mode_label": mode_label,
        "premium_provenance": premium_provenance,
        "source_rows": {"nifty": len(cash), "india_vix": len(vix), "option_quotes": len(options)},
        "date_range": {
            "start": str(pd.to_datetime(cash["date"]).min().date()),
            "end": str(pd.to_datetime(cash["date"]).max().date()),
        },
        "capital_inr": CAPITAL_INR,
        "held_out_months": heldout_months,
        "development_cycles": int(cycle_features["development"].sum()),
        "embargo_cycles_excluded_from_development": int(
            (~cycle_features["held_out"] & ~cycle_features["development"]).sum()
        ),
        "held_out_cycles": int(cycle_features["held_out"].sum()),
        "held_out_cycle_range": [
            str(cycle_features.loc[cycle_features["held_out"], "cycle_id"].iloc[0]),
            str(cycle_features.loc[cycle_features["held_out"], "cycle_id"].iloc[-1]),
        ],
        "combined_model": {
            "model": "StandardScaler + Ridge",
            "alpha": COMBINED_RIDGE_ALPHA,
            "minimum_matured_training_cycles": MIN_TRAIN_MONTHS,
            "target": "forward 30-calendar-day VRP",
            "maturity_rule": "training entry date + 30 calendar days <= prediction entry date",
        },
        "threshold_selection": (
            "Signal thresholds were frozen from simulated-premium development data; no thresholds were tuned on these matched cycles."
            if frozen_signal_thresholds
            else "Candidate signal quantiles selected by net Sharpe on development cycles only; final held-out cycles were never used to set cutoffs."
        ),
        "signal_evaluation_note": (
            "Exploratory analysis on the previously seen 24-cycle NSE holdout."
            if requested_mode == "real_options"
            else "Matched 24-cycle comparison with thresholds frozen from the prior simulated-premium development sample."
            if frozen_signal_thresholds
            else "Simulated-premium development and holdout evaluation."
        ),
        "original_filtered_reference": {
            "published_heldout_thresholds": selected_params,
            "published_rule_condition": condition,
            "note": "The original trades_filtered.csv is the fixed-config historical trade log; the official selected-threshold held-out baseline is reconstructed from the always-sell log and verified against reports/held_out_comparison.csv.",
        },
        "walk_forward": {
            "training": "expanding",
            "minimum_training_cycles": int(strategy_config.get("walk_forward", {}).get("min_train_months", MIN_TRAIN_MONTHS)),
            "test_step_cycles": int(strategy_config.get("walk_forward", {}).get("step_months", WF_STEP_MONTHS)),
            "embargo": "training expiry must precede first test entry",
        },
        "original_report_references": {
            "full_period": str((reports / "strategy_comparison.csv").relative_to(root)),
            "held_out": str((reports / "held_out_comparison.csv").relative_to(root)),
        },
        "statistical_notes": "Held-out paired Newey-West HAC tests compare each new filter with always-sell. Paired stationary block bootstrap CIs and Holm adjustment are included.",
        "matched_volatility_note": "Post-hoc normalization of observed returns to 5% annualized volatility; does not change trade sizing, transaction costs, margin or executable performance.",
        "original_full_report_rows": len(original_full),
        "original_heldout_report_rows": len(original_heldout),
    }
    (output / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    if requested_mode == "simulated_bs":
        generate_animations(root, reports_dir=reports)
    return {"output_dir": output, "metrics": metrics_table, "metadata": metadata, "tests": test_tables}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--data-mode", required=True, choices=("real_options", "simulated_bs", "synthetic"))
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--reports-dir", type=Path)
    args = parser.parse_args()
    if args.bootstrap_reps < 100:
        parser.error("--bootstrap-reps must be at least 100")
    result = run_experiments(
        args.root, args.data_mode, args.bootstrap_reps,
        processed_dir=args.processed_dir, reports_dir=args.reports_dir,
    )
    print(f"Experiment outputs written to {result['output_dir']}")
    print(result["metrics"].query("sample == 'held_out'")[
        ["strategy", "net_pnl_inr", "annualized_vol_pct", "sharpe_ratio", "max_drawdown_pct"]
    ].to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
