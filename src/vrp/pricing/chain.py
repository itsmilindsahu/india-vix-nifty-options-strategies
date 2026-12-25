"""Option chain utilities for strike rounding, chain lookup, and leg selection."""

from typing import Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def round_strike(spot: float, step: int = 50) -> float:
    """Round a continuous target price to the nearest listed strike increment."""
    return float(round(spot / step) * step)


def get_atm_strike(spot: float, step: int = 50) -> float:
    """Get the nearest ATM strike."""
    return round_strike(spot, step)


def get_condor_strikes(
    spot: float,
    vix: float,
    days_to_expiry: float,
    k_sigma: float = 1.0,
    wing_offset_sigma: float = 1.0,
    strike_step: int = 50,
) -> dict:
    """
    Calculate strikes for an Iron Condor:
    sigma_entry = spot * (vix / 100) * sqrt(T / 365)
    Short Call: S + k * sigma
    Long Call: Short Call + wing_offset * sigma
    Short Put: S - k * sigma
    Long Put: Short Put - wing_offset * sigma
    All rounded to nearest strike_step.
    """
    t_years = max(days_to_expiry / 365.0, 1.0 / 365.0)
    sigma_1y = (vix / 100.0)
    sigma_entry = spot * sigma_1y * np.sqrt(t_years)

    short_call_target = spot + k_sigma * sigma_entry
    long_call_target = short_call_target + wing_offset_sigma * sigma_entry

    short_put_target = spot - k_sigma * sigma_entry
    long_put_target = short_put_target - wing_offset_sigma * sigma_entry

    sc = round_strike(short_call_target, strike_step)
    lc = round_strike(long_call_target, strike_step)
    sp = round_strike(short_put_target, strike_step)
    lp = round_strike(long_put_target, strike_step)

    # Ensure monotonic ordering: LP < SP < SC < LC
    if lp >= sp:
        lp = sp - strike_step
    if lc <= sc:
        lc = sc + strike_step

    return {
        "short_put": sp,
        "long_put": lp,
        "short_call": sc,
        "long_call": lc,
        "sigma_entry": float(sigma_entry),
    }


def lookup_option_quote(
    chain_df: pd.DataFrame,
    date: pd.Timestamp,
    expiry: pd.Timestamp,
    strike: float,
    option_type: str,
    price_field: str = "settle_price",
    min_contracts: int = 0,
    min_open_interest: int = 0,
) -> Optional[dict]:
    """
    Lookup a specific option quote on entry or exit date.
    Returns dict only when price and configurable volume/OI thresholds pass.
    """
    opt_type = option_type.upper()
    if chain_df.empty:
        return None

    mask = (
        (chain_df["date"] == date)
        & (chain_df["expiry"] == expiry)
        & (chain_df["strike"] == strike)
        & (chain_df["option_type"] == opt_type)
    )
    matches = chain_df[mask]
    if matches.empty:
        return None

    row = matches.iloc[0]
    price = float(row.get(price_field, row.get("settle_price", row.get("close", 0.0))))
    contracts = int(row.get("contracts", 0))
    open_interest = int(row.get("open_interest", 0))
    if contracts < min_contracts:
        logger.warning(
            "Rejecting quote %s %s %s %s: contracts %d below minimum %d",
            date, expiry, strike, opt_type, contracts, min_contracts,
        )
        return None
    if open_interest < min_open_interest:
        logger.warning(
            "Rejecting quote %s %s %s %s: open interest %d below minimum %d",
            date, expiry, strike, opt_type, open_interest, min_open_interest,
        )
        return None

    return {
        "price": price,
        "contracts": contracts,
        "open_interest": open_interest,
        "settle_price": float(row.get("settle_price", price)),
        "close": float(row.get("close", price)),
        "spread_proxy": (
            max(float(row["high"]) - float(row["low"]), 0.0) / 2.0
            if "high" in row.index and "low" in row.index
            and pd.notna(row["high"]) and pd.notna(row["low"])
            else 0.0
        ),
    }

