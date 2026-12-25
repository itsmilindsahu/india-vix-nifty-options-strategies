"""P2 diagnostics: Black-76 pricing error, intra-cycle margin stress, matched-notional scaling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vrp.pricing.bs import black76_price, bs_price


def compute_black76_error_table(
    trades_df: pd.DataFrame,
    options_df: pd.DataFrame,
    risk_free_rate: float = 0.065,
) -> pd.DataFrame:
    """Compare spot Black-Scholes and forward Black-76 ATM straddle premiums to NSE market prices.

    If futures rows (``instrument`` starting with ``FUT``/``IDF``) exist for the cycle's
    entry date and expiry, uses the futures settle price as the forward ``F``; otherwise
    falls back to cost-of-carry ``S * exp(r * T)`` and marks ``forward_source``.
    """
    opts = options_df.copy()
    opts["date"] = pd.to_datetime(opts["date"])
    opts["expiry"] = pd.to_datetime(opts["expiry"])
    opts["instrument_u"] = opts.get("instrument", pd.Series("", index=opts.index)).astype(str).str.upper()
    opts["opt_type_u"] = opts["option_type"].astype(str).str.upper()

    is_fut = opts["instrument_u"].str.startswith(("FUT", "IDF"))
    fut_df = opts[is_fut]
    opt_only = opts[~is_fut]

    rows = []
    for _, trade in trades_df.iterrows():
        if bool(trade.get("skipped", False)):
            continue
        entry = pd.Timestamp(trade["entry_date"])
        expiry = pd.Timestamp(trade["expiry_date"])
        spot = float(trade["spot_entry"])
        vix = float(trade["vix_entry"])
        sigma = vix / 100.0
        t_years = max((expiry - entry).days, 1) / 365.0
        qty = float(trade["total_qty"])
        market_straddle_pts = float(trade["gross_entry_cash"]) / qty if qty > 0 else np.nan

        day_opts = opt_only[(opt_only["date"] == entry) & (opt_only["expiry"] == expiry)]
        if day_opts.empty:
            continue
        strikes = np.sort(day_opts["strike"].dropna().astype(float).unique())
        if len(strikes) == 0:
            continue
        atm_strike = float(strikes[int(np.argmin(np.abs(strikes - spot)))])

        # Determine forward price F
        day_fut = fut_df[(fut_df["date"] == entry) & (fut_df["expiry"] == expiry)]
        if not day_fut.empty and pd.notna(day_fut["settle_price"].iloc[0]) and float(day_fut["settle_price"].iloc[0]) > 0:
            forward = float(day_fut["settle_price"].iloc[0])
            forward_source = "futures_settle"
        else:
            forward = spot * float(np.exp(risk_free_rate * t_years))
            forward_source = "spot_carry_proxy"

        bs_ce = float(bs_price(spot, atm_strike, t_years, risk_free_rate, sigma, "CE"))
        bs_pe = float(bs_price(spot, atm_strike, t_years, risk_free_rate, sigma, "PE"))
        bs_straddle = bs_ce + bs_pe

        b76_ce = float(black76_price(forward, atm_strike, t_years, risk_free_rate, sigma, "CE"))
        b76_pe = float(black76_price(forward, atm_strike, t_years, risk_free_rate, sigma, "PE"))
        b76_straddle = b76_ce + b76_pe

        # Direct ATM market straddle quote (for apples-to-apples comparison)
        ce_q = day_opts[(day_opts["strike"] == atm_strike) & (day_opts["opt_type_u"].isin(("CE", "CALL", "C")))]
        pe_q = day_opts[(day_opts["strike"] == atm_strike) & (day_opts["opt_type_u"].isin(("PE", "PUT", "P")))]
        if not ce_q.empty and not pe_q.empty:
            mkt_atm_pts = float(ce_q["settle_price"].iloc[0]) + float(pe_q["settle_price"].iloc[0])
        else:
            mkt_atm_pts = market_straddle_pts

        rows.append(
            {
                "cycle_id": str(trade["cycle_id"]),
                "entry_date": entry.date().isoformat(),
                "expiry_date": expiry.date().isoformat(),
                "days_to_expiry": int((expiry - entry).days),
                "spot_entry": spot,
                "forward_entry": forward,
                "forward_source": forward_source,
                "atm_strike": atm_strike,
                "vix_entry": vix,
                "market_straddle_pts": mkt_atm_pts,
                "bs_straddle_pts": bs_straddle,
                "black76_straddle_pts": b76_straddle,
                "bs_error_pts": bs_straddle - mkt_atm_pts,
                "black76_error_pts": b76_straddle - mkt_atm_pts,
                "bs_error_pct": ((bs_straddle - mkt_atm_pts) / mkt_atm_pts * 100.0) if mkt_atm_pts > 0 else np.nan,
                "black76_error_pct": ((b76_straddle - mkt_atm_pts) / mkt_atm_pts * 100.0) if mkt_atm_pts > 0 else np.nan,
                "lot_size": int(trade["lot_size"]),
                "num_lots": int(trade["num_lots"]),
                "bs_error_inr": (bs_straddle - mkt_atm_pts) * qty,
                "black76_error_inr": (b76_straddle - mkt_atm_pts) * qty,
            }
        )
    return pd.DataFrame(rows)


def compute_margin_stress(
    trades_df: pd.DataFrame,
    options_df: pd.DataFrame,
    cash_df: pd.DataFrame,
    margin_pct_of_notional: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily mark-to-market path, peak margin proxy, and worst intra-cycle loss."""
    opts = options_df.copy()
    opts["date"] = pd.to_datetime(opts["date"])
    opts["expiry"] = pd.to_datetime(opts["expiry"])
    opts["opt_type_u"] = opts["option_type"].astype(str).str.upper()
    if "instrument" in opts.columns:
        opts = opts[~opts["instrument"].astype(str).str.upper().str.startswith(("FUT", "IDF"))]

    cash = cash_df.copy()
    cash["date"] = pd.to_datetime(cash["date"])
    spot_map = dict(zip(cash["date"], pd.to_numeric(cash["close"], errors="coerce")))

    mtm_rows = []
    summary_rows = []
    for _, trade in trades_df.iterrows():
        if bool(trade.get("skipped", False)):
            continue
        cycle_id = str(trade["cycle_id"])
        entry = pd.Timestamp(trade["entry_date"])
        expiry = pd.Timestamp(trade["expiry_date"])
        spot_entry = float(trade["spot_entry"])
        qty = float(trade["total_qty"])
        fixed_capital = float(trade["fixed_capital"])
        entry_premium_pts = float(trade["gross_entry_cash"]) / qty if qty > 0 else 0.0

        cycle_opts = opts[(opts["date"] >= entry) & (opts["date"] <= expiry) & (opts["expiry"] == expiry)]
        if cycle_opts.empty:
            continue
        entry_opts = cycle_opts[cycle_opts["date"] == entry]
        strikes = np.sort(entry_opts["strike"].dropna().astype(float).unique())
        if len(strikes) == 0:
            continue
        atm_strike = float(strikes[int(np.argmin(np.abs(strikes - spot_entry)))])

        ce_days = cycle_opts[(cycle_opts["strike"] == atm_strike) & (cycle_opts["opt_type_u"].isin(("CE", "CALL", "C")))].sort_values("date")
        pe_days = cycle_opts[(cycle_opts["strike"] == atm_strike) & (cycle_opts["opt_type_u"].isin(("PE", "PUT", "P")))].sort_values("date")
        daily = ce_days[["date", "settle_price"]].rename(columns={"settle_price": "ce_settle"}).merge(
            pe_days[["date", "settle_price"]].rename(columns={"settle_price": "pe_settle"}),
            on="date",
            how="inner",
        )
        if daily.empty:
            continue

        worst_mtm = np.inf
        worst_date = ""
        peak_margin = -np.inf
        peak_margin_date = ""

        for _, day in daily.iterrows():
            dt = pd.Timestamp(day["date"])
            day_spot = float(spot_map.get(dt, spot_entry))
            if dt == expiry:
                # NSE UDiFF bhavcopy stores the underlying final settlement value
                # in settle_price on expiry day; value expiring options intrinsically.
                straddle_mtm_pts = max(day_spot - atm_strike, 0.0) + max(atm_strike - day_spot, 0.0)
            else:
                straddle_mtm_pts = float(day["ce_settle"]) + float(day["pe_settle"])
            unrealized_pnl = (entry_premium_pts - straddle_mtm_pts) * qty
            day_margin = margin_pct_of_notional * day_spot * qty

            if unrealized_pnl < worst_mtm:
                worst_mtm = unrealized_pnl
                worst_date = dt.date().isoformat()
            if day_margin > peak_margin:
                peak_margin = day_margin
                peak_margin_date = dt.date().isoformat()

            mtm_rows.append(
                {
                    "cycle_id": cycle_id,
                    "date": dt.date().isoformat(),
                    "atm_strike": atm_strike,
                    "spot": day_spot,
                    "straddle_settle_pts": straddle_mtm_pts,
                    "unrealized_pnl_inr": unrealized_pnl,
                    "margin_proxy_inr": day_margin,
                    "unrealized_pnl_pct_capital": unrealized_pnl / fixed_capital * 100.0 if fixed_capital > 0 else np.nan,
                }
            )

        summary_rows.append(
            {
                "cycle_id": cycle_id,
                "entry_date": entry.date().isoformat(),
                "expiry_date": expiry.date().isoformat(),
                "terminal_net_pnl_inr": float(trade["net_pnl"]),
                "worst_intracycle_pnl_inr": float(worst_mtm),
                "worst_intracycle_date": worst_date,
                "worst_intracycle_pct_capital": float(worst_mtm / fixed_capital * 100.0) if fixed_capital > 0 else np.nan,
                "peak_margin_proxy_inr": float(peak_margin),
                "peak_margin_date": peak_margin_date,
                "peak_margin_pct_capital": float(peak_margin / fixed_capital * 100.0) if fixed_capital > 0 else np.nan,
                "intracycle_worse_than_terminal_inr": float(min(0.0, worst_mtm - float(trade["net_pnl"]))),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(mtm_rows)


def compute_matched_notional_comparison(
    always_sell_df: pd.DataFrame,
    vix_scaled_df: pd.DataFrame,
    capital_inr: float = 5_000_000.0,
) -> pd.DataFrame:
    """Compare VIX-scaled with always-sell scaled to the exact same average notional.

    The scaling ratio is purely ``mean_notional(vix_scaled) / mean_notional(always_sell)``
    determined without reference to P&L (fixed in advance rule).
    """
    a = always_sell_df.sort_values("cycle_id").copy()
    v = vix_scaled_df.sort_values("cycle_id").copy()
    a["notional"] = pd.to_numeric(a["spot_entry"], errors="coerce") * pd.to_numeric(a["total_qty"], errors="coerce")
    v["notional"] = pd.to_numeric(v["spot_entry"], errors="coerce") * pd.to_numeric(v["total_qty"], errors="coerce")

    mean_a = float(a["notional"].mean())
    mean_v = float(v["notional"].mean())
    scale = mean_v / mean_a if mean_a > 0 else 1.0

    def _row(label: str, pnl_series: pd.Series, notional_series: pd.Series, scale_factor: float) -> dict:
        rets = pnl_series / capital_inr
        std = float(rets.std(ddof=1)) if len(rets) > 1 else 0.0
        sharpe = float((rets.mean() / std) * np.sqrt(12.0)) if std > 1e-9 else 0.0
        cum = np.concatenate([[capital_inr], capital_inr + np.cumsum(pnl_series.to_numpy(dtype=float))])
        peaks = np.maximum.accumulate(cum)
        dd = (cum - peaks) / peaks
        return {
            "strategy": label,
            "notional_scale_factor": scale_factor,
            "avg_notional_inr": float(notional_series.mean()),
            "total_net_pnl_inr": float(pnl_series.sum()),
            "mean_monthly_net_pnl_inr": float(pnl_series.mean()),
            "ann_return_on_capital_pct": float(rets.mean() * 12.0 * 100.0),
            "ann_vol_pct": float(std * np.sqrt(12.0) * 100.0),
            "option_pnl_sharpe": sharpe,
            "max_drawdown_pct": float(dd.min() * 100.0),
            "worst_cycle_pnl_inr": float(pnl_series.min()),
        }

    return pd.DataFrame(
        [
            _row("Always sell (unscaled)", a["net_pnl"], a["notional"], 1.0),
            _row("Always sell (matched avg notional)", a["net_pnl"] * scale, a["notional"] * scale, scale),
            _row("VIX scaled", v["net_pnl"], v["notional"], 1.0),
        ]
    )


def run_p2_diagnostics(
    reports_dir: Path,
    processed_dir: Path,
    risk_free_rate: float = 0.065,
    margin_pct_of_notional: float = 0.20,
    capital_inr: float = 5_000_000.0,
) -> dict[str, pd.DataFrame]:
    """Run all three P2 diagnostics and save CSVs into ``reports_dir``."""
    always_sell = pd.read_csv(reports_dir / "trades_always_sell.csv")
    vix_scaled = pd.read_csv(reports_dir / "trades_vix_scaled.csv")
    options_df = pd.read_parquet(processed_dir / "options.parquet")
    cash_df = pd.read_parquet(processed_dir / "cash.parquet")

    b76 = compute_black76_error_table(always_sell, options_df, risk_free_rate=risk_free_rate)
    b76.to_csv(reports_dir / "black76_vs_market_errors.csv", index=False)

    stress_summary, mtm_path = compute_margin_stress(
        always_sell, options_df, cash_df, margin_pct_of_notional=margin_pct_of_notional
    )
    stress_summary.to_csv(reports_dir / "margin_stress_summary.csv", index=False)
    mtm_path.to_csv(reports_dir / "daily_mtm_path.csv", index=False)

    matched_notional = compute_matched_notional_comparison(
        always_sell, vix_scaled, capital_inr=capital_inr
    )
    matched_notional.to_csv(reports_dir / "matched_notional_comparison.csv", index=False)

    return {
        "black76_errors": b76,
        "margin_stress_summary": stress_summary,
        "daily_mtm_path": mtm_path,
        "matched_notional": matched_notional,
    }
