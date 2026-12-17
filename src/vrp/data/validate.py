"""Data Validation Suite: Enforces data contracts, invariants, and economic sanity checks."""

import logging
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when market data violates fundamental structural or economic invariants."""
    pass


def drop_incomplete_latest_bar(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the latest bar when OHLC values are incomplete or intraday-looking."""
    if df.empty:
        return df.copy()
    result = df.copy()
    required = [column for column in ("open", "high", "low", "close") if column in result.columns]
    if "date" not in result.columns or not required:
        return result
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    result = result.sort_values("date").reset_index(drop=True)
    latest = result.iloc[-1:]
    incomplete = latest[required].isna().any(axis=1)
    zero = (latest[required] <= 0).any(axis=1)
    if bool(incomplete.iloc[0]) or bool(zero.iloc[0]):
        return result.iloc[:-1].copy()
    return result


def validate_vix_series(
    df: pd.DataFrame,
    min_vix: float = 5.0,
    max_vix: float = 120.0,
) -> None:
    """Validate India VIX daily time series."""
    if df.empty:
        raise DataValidationError("VIX DataFrame is empty.")

    required_cols = ["date", "close"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise DataValidationError(f"VIX DataFrame missing required columns: {missing}")

    # Check for NaN dates or closes
    if df["date"].isna().any():
        raise DataValidationError("VIX series contains null dates.")
    if df["close"].isna().any():
        null_count = df["close"].isna().sum()
        raise DataValidationError(f"VIX series contains {null_count} null close values.")

    # Check for duplicate dates
    dup_dates = df[df.duplicated(subset=["date"], keep=False)]
    if not dup_dates.empty:
        raise DataValidationError(f"Duplicate dates found in VIX series: {dup_dates['date'].tolist()[:5]}")

    # Plausible range bounds check
    violators = df[(df["close"] < min_vix) | (df["close"] > max_vix)]
    if not violators.empty:
        raise DataValidationError(
            f"VIX values outside plausible range [{min_vix}, {max_vix}]:\n"
            f"{violators[['date', 'close']].head()}"
        )


def validate_cash_series(
    df: pd.DataFrame,
    max_calendar_gap_days: int = 7,
) -> None:
    """Validate Nifty 50 Cash index time series."""
    if df.empty:
        raise DataValidationError("Cash DataFrame is empty.")

    required_cols = ["date", "close"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise DataValidationError(f"Cash DataFrame missing required columns: {missing}")

    if df["date"].isna().any():
        raise DataValidationError("Cash series contains null dates.")

    if (df["close"] <= 0).any():
        violators = df[df["close"] <= 0]
        raise DataValidationError(f"Non-positive closing prices found in cash series:\n{violators.head()}")

    # Duplicates check
    dup_dates = df[df.duplicated(subset=["date"], keep=False)]
    if not dup_dates.empty:
        raise DataValidationError(f"Duplicate dates found in cash series: {dup_dates['date'].tolist()[:5]}")

    # Calendar gap check
    df_sorted = df.sort_values("date")
    diffs = df_sorted["date"].diff().dt.days
    large_gaps = df_sorted[diffs > max_calendar_gap_days]
    if not large_gaps.empty:
        logger.warning(
            "Found %d trading gaps larger than %d days in cash series. Dates:\n%s",
            len(large_gaps),
            max_calendar_gap_days,
            large_gaps[["date"]].head(),
        )


def validate_options_bhavcopy(
    df: pd.DataFrame,
    atm_parity_tolerance: float = 0.20,
    risk_free_rate: float = 0.065,
) -> None:
    """
    Validate options quotes against structural and pricing invariants:
    1. Primary key uniqueness: (date, expiry, strike, option_type)
    2. Non-negative prices: open, high, low, close, settle_price >= 0
    3. Expiry >= trade date
    4. Put-Call Parity sanity check on ATM strikes
    """
    if df.empty:
        return

    required_cols = ["date", "expiry", "strike", "option_type", "settle_price"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise DataValidationError(f"Options DataFrame missing required columns: {missing}")

    # Primary key uniqueness check
    pk_cols = ["date", "expiry", "strike", "option_type"]
    dups = df[df.duplicated(subset=pk_cols, keep=False)]
    if not dups.empty:
        raise DataValidationError(
            f"Found {len(dups)} duplicate option records on key {pk_cols}:\n{dups[pk_cols].head()}"
        )

    # Non-negative prices check
    for price_col in ["open", "high", "low", "close", "settle_price"]:
        if price_col in df.columns:
            negatives = df[df[price_col] < 0]
            if not negatives.empty:
                raise DataValidationError(
                    f"Negative values detected in column '{price_col}':\n{negatives.head()}"
                )

    # Expiry >= Date check
    invalid_expiries = df[df["expiry"] < df["date"]]
    if not invalid_expiries.empty:
        raise DataValidationError(
            f"Expiry precedes trading date in {len(invalid_expiries)} records:\n"
            f"{invalid_expiries[['date', 'expiry', 'strike', 'option_type']].head()}"
        )

    # Put-Call Parity Check for ATM options
    # C - P = S - K * exp(-r * T)
    if "underlying_close" in df.columns and df["underlying_close"].notna().any():
        atm_candidates = df.dropna(subset=["underlying_close", "settle_price"])
        if not atm_candidates.empty:
            # Pivot CE and PE
            pivoted = atm_candidates.pivot_table(
                index=["date", "expiry", "strike", "underlying_close"],
                columns="option_type",
                values="settle_price",
                aggfunc="first",
            ).reset_index()

            if "CE" in pivoted.columns and "PE" in pivoted.columns:
                pivoted = pivoted.dropna(subset=["CE", "PE"])
                if not pivoted.empty:
                    # Select near-ATM strikes (|S - K| / S < 0.01)
                    rel_diff = np.abs(pivoted["strike"] - pivoted["underlying_close"]) / pivoted["underlying_close"]
                    atm_opts = pivoted[rel_diff < 0.01].copy()

                    if not atm_opts.empty:
                        # T in years
                        t_years = np.maximum((atm_opts["expiry"] - atm_opts["date"]).dt.days / 365.0, 1.0 / 365.0)
                        discount = np.exp(-risk_free_rate * t_years)
                        theoretical_diff = atm_opts["underlying_close"] - atm_opts["strike"] * discount
                        actual_diff = atm_opts["CE"] - atm_opts["PE"]

                        # Discrepancy normalized by underlying price
                        discrepancy = np.abs(actual_diff - theoretical_diff) / atm_opts["underlying_close"]
                        large_violations = atm_opts[discrepancy > atm_parity_tolerance]
                        if len(large_violations) > len(atm_opts) * 0.20:
                            raise DataValidationError(
                                f"Put-Call parity severely violated in {len(large_violations)} ATM quotes "
                                f"(tolerance {atm_parity_tolerance}):\n{large_violations.head()}"
                            )

