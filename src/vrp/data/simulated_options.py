"""Black-Scholes option-chain generation using real cash and India VIX inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vrp.pricing.bs import bs_price
from vrp.pricing.chain import round_strike


def _monthly_expiry_dates(trading_dates: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Use the last monthly Tuesday since Sep 2025, and Thursday before then."""
    dates = pd.DatetimeIndex(trading_dates).normalize().unique().sort_values()
    if dates.empty:
        return []

    monthly_dates = []
    for month in pd.period_range(dates[0].to_period("M"), dates[-1].to_period("M"), freq="M"):
        standard_weekday = 1 if month >= pd.Period("2025-09", freq="M") else 3
        target_expiry = month.end_time.normalize()
        while target_expiry.day_of_week != standard_weekday:
            target_expiry -= pd.Timedelta(days=1)
        if target_expiry > dates[-1]:
            continue
        # Holiday rollback: use the last observed trading date on or before
        # the standard expiry weekday.
        month_dates = dates[(dates.to_period("M") == month) & (dates <= target_expiry)]
        if not month_dates.empty:
            monthly_dates.append(pd.Timestamp(month_dates[-1]))
    return monthly_dates


def generate_simulated_option_chain(
    cash_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    strike_step: int = 50,
    strikes_each_side: int = 100,
    risk_free_rate: float = 0.065,
) -> pd.DataFrame:
    """Create monthly entry-date quotes; these are simulated premiums, never NSE prices."""
    cash = cash_df[["date", "close"]].copy()
    vix = vix_df[["date", "close"]].copy().rename(columns={"close": "vix_close"})
    cash["date"] = pd.to_datetime(cash["date"]).dt.normalize()
    vix["date"] = pd.to_datetime(vix["date"]).dt.normalize()
    merged = cash.merge(vix, on="date", how="inner").sort_values("date").reset_index(drop=True)
    if merged.empty:
        raise ValueError("Real VIX and Nifty series have no overlapping trading dates")

    trading_dates = pd.DatetimeIndex(merged["date"])
    expiry_dates = _monthly_expiry_dates(trading_dates)
    records = []
    for expiry in expiry_dates:
        target_entry = expiry - pd.Timedelta(days=30)
        entry_rows = merged[(merged["date"] >= target_entry) & (merged["date"] < expiry)]
        if entry_rows.empty:
            continue
        entry = entry_rows.iloc[0]
        spot = float(entry["close"])
        volatility = max(float(entry["vix_close"]) / 100.0, 0.0001)
        time_to_expiry = max((expiry - entry["date"]).days / 365.0, 1.0 / 365.0)
        atm = round_strike(spot, strike_step)
        strikes = atm + np.arange(-strikes_each_side, strikes_each_side + 1) * strike_step
        strikes = strikes[strikes > 0]

        for strike in strikes:
            for option_type in ("CE", "PE"):
                premium = float(
                    bs_price(
                        spot,
                        float(strike),
                        time_to_expiry,
                        risk_free_rate,
                        volatility,
                        option_type=option_type,
                    )
                )
                records.append({
                    "date": pd.Timestamp(entry["date"]),
                    "symbol": "NIFTY",
                    "instrument": "OPTIDX",
                    "expiry": expiry,
                    "strike": float(strike),
                    "option_type": option_type,
                    "open": premium,
                    "high": premium,
                    "low": premium,
                    "close": premium,
                    "settle_price": premium,
                    "contracts": 0,
                    "open_interest": 0,
                    "underlying_close": spot,
                    "is_synthetic": False,
                    "premium_mode": "simulated_bs",
                })

    return pd.DataFrame.from_records(records)
