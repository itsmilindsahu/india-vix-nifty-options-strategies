"""Variance Risk Premium (VRP) Calculation and Descriptive Statistics."""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd


def compute_realized_variance(
    cash_df: pd.DataFrame,
    calendar_days: int = 30,
    demean: bool = False,
    annualization_days: int = 252,
) -> pd.Series:
    """
    Compute forward annualized realized variance over the next `calendar_days` calendar days:
    RV_{t, t+30} = (252 / n) * sum_{i=1}^n (r_i - mu)^2
    where r_i = ln(S_i / S_{i-1}) for trading days in (date_t, date_t + calendar_days].
    
    NOTE: THIS IS AN EX-POST LABEL COMPUTED FROM FUTURE DATA.
    """
    df = cash_df.sort_values("date").reset_index(drop=True)
    dates = df["date"].values
    closes = df["close"].values
    n_obs = len(df)

    rv_series = np.full(n_obs, np.nan)

    # Precompute daily log returns
    log_returns = np.zeros(n_obs)
    log_returns[1:] = np.log(closes[1:] / closes[:-1])

    for i in range(n_obs):
        start_date = pd.Timestamp(dates[i])
        end_date = start_date + pd.Timedelta(days=calendar_days)

        # Slice trading days strictly after start_date up to end_date
        # In terms of returns, day k's return r_k uses prices between day k-1 and day k
        # So we look at returns for indices where date is in (start_date, end_date]
        mask = (dates > np.datetime64(start_date)) & (dates <= np.datetime64(end_date))
        rets = log_returns[mask]
        n_trading = len(rets)

        if n_trading >= 5:  # require at least 5 trading days in forward window
            mu = np.mean(rets) if demean else 0.0
            sum_sq = np.sum((rets - mu) ** 2)
            rv = (annualization_days / n_trading) * sum_sq
            rv_series[i] = rv

    return pd.Series(rv_series, index=df.index, name=f"rv_{calendar_days}d")


def compute_vrp(
    cash_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    calendar_days: int = 30,
    demean: bool = False,
    annualization_days: int = 252,
) -> pd.DataFrame:
    """
    Compute VRP_t = (VIX_t / 100)^2 - RV_{t, t+30}.
    Positive VRP indicates variance premium (IV > realized variance).
    """
    # Merge cash and vix on date
    merged = pd.merge(
        cash_df[["date", "close"]].rename(columns={"close": "cash_close"}),
        vix_df[["date", "close"]].rename(columns={"close": "vix_close"}),
        on="date",
        how="inner",
    ).sort_values("date").reset_index(drop=True)

    # Calculate forward RV
    rv_series = compute_realized_variance(
        cash_df=pd.DataFrame({"date": merged["date"], "close": merged["cash_close"]}),
        calendar_days=calendar_days,
        demean=demean,
        annualization_days=annualization_days,
    )

    merged["rv_forward"] = rv_series
    merged["implied_var"] = (merged["vix_close"] / 100.0) ** 2
    merged["vrp"] = merged["implied_var"] - merged["rv_forward"]

    # Implied vol vs Realized vol in annualized % terms
    merged["realized_vol_pct"] = np.sqrt(np.maximum(merged["rv_forward"], 0.0)) * 100.0
    merged["vol_spread_pct"] = merged["vix_close"] - merged["realized_vol_pct"]

    return merged


def summarize_vrp_distribution(vrp_df: pd.DataFrame) -> dict:
    """Compute detailed summary statistics of the VRP distribution."""
    valid_vrp = vrp_df["vrp"].dropna()
    if valid_vrp.empty:
        return {}

    pct_negative = float((valid_vrp < 0).mean() * 100.0)
    pct_positive = 100.0 - pct_negative

    # Autocorrelation for lags 1, 5, 21
    autocorr_1d = float(valid_vrp.autocorr(lag=1)) if len(valid_vrp) > 2 else np.nan
    autocorr_5d = float(valid_vrp.autocorr(lag=5)) if len(valid_vrp) > 6 else np.nan
    autocorr_21d = float(valid_vrp.autocorr(lag=21)) if len(valid_vrp) > 22 else np.nan

    return {
        "count": int(len(valid_vrp)),
        "mean_variance": float(valid_vrp.mean()),
        "std_variance": float(valid_vrp.std()),
        "median_variance": float(valid_vrp.median()),
        "skewness": float(valid_vrp.skew()),
        "kurtosis": float(valid_vrp.kurtosis()),
        "pct_negative": pct_negative,
        "pct_positive": pct_positive,
        "autocorr_lag1": autocorr_1d,
        "autocorr_lag5": autocorr_5d,
        "autocorr_lag21": autocorr_21d,
        "mean_vol_spread_pts": float(vrp_df["vol_spread_pct"].dropna().mean()),
        "median_vol_spread_pts": float(vrp_df["vol_spread_pct"].dropna().median()),
    }


def breakdown_vrp_by_year(vrp_df: pd.DataFrame) -> pd.DataFrame:
    """Produce annual breakdown table of VRP and vol spread."""
    df = vrp_df.dropna(subset=["vrp"]).copy()
    df["year"] = df["date"].dt.year

    grouped = df.groupby("year").agg(
        observations=("vrp", "count"),
        mean_vrp=("vrp", "mean"),
        median_vrp=("vrp", "median"),
        std_vrp=("vrp", "std"),
        pct_negative=("vrp", lambda x: (x < 0).mean() * 100.0),
        mean_vix=("vix_close", "mean"),
        mean_realized_vol=("realized_vol_pct", "mean"),
        mean_vol_spread=("vol_spread_pct", "mean"),
    ).reset_index()

    return grouped

