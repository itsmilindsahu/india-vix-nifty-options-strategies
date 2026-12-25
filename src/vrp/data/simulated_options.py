"""Black-Scholes option-chain generation using real cash and India VIX inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vrp.pricing.bs import bs_price
from vrp.pricing.chain import round_strike
from vrp.data.calendar import monthly_entry_dates, monthly_expiry_dates


def _monthly_expiry_dates(trading_dates: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Compatibility wrapper around the shared monthly expiry calendar."""
    return monthly_expiry_dates(trading_dates)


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
    expiry_entry_pairs = monthly_entry_dates(trading_dates, _monthly_expiry_dates(trading_dates))
    records = []
    for expiry, entry_date in expiry_entry_pairs:
        entry_rows = merged[merged["date"] == entry_date]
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
