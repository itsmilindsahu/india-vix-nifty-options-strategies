"""Synthetic Market Data Generator: Calibrated Heston dynamics, VIX series, and BS option chains.
ALL OUTPUTS FROM THIS MODULE ARE CLEARLY WATERMARKED AS SYNTHETIC.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from vrp.pricing.bs import bs_price
from vrp.pricing.chain import round_strike

SYNTHETIC_LABEL = "SYNTHETIC"


def generate_synthetic_market_data(
    start_date: str = "2018-01-01",
    end_date: str = "2024-12-31",
    initial_spot: float = 10500.0,
    mu: float = 0.11,
    kappa: float = 3.5,
    theta: float = 0.035,               # Long-run variance (sqrt ~ 18.7%)
    xi: float = 0.45,                   # Vol of vol
    rho: float = -0.70,                 # Leverage effect
    initial_var: float = 0.030,
    vrp_premium_vol_pts: float = 2.5,   # VIX is on avg 2.5 vol pts higher than implied realized vol
    seed: int = 42,
    strike_step: int = 50,
    num_strikes_each_side: int = 15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic Nifty 50 daily cash, India VIX, and monthly options bhavcopy.
    Calibrated Heston simulation with a negative correlation (leverage effect)
    and an explicit COVID-19 volatility shock regime in Feb-May 2020.
    """
    np.random.seed(seed)

    # 1. Generate trading calendar (weekdays)
    all_dates = pd.date_range(start=start_date, end=end_date, freq="B")
    n_days = len(all_dates)
    dt = 1.0 / 252.0

    # 2. Simulate Heston Stochastic Volatility
    spots = np.zeros(n_days)
    variances = np.zeros(n_days)
    vix_series = np.zeros(n_days)

    spots[0] = initial_spot
    variances[0] = initial_var

    # Correlated Brownian motions
    z1 = np.random.normal(0, 1, n_days)
    z2 = rho * z1 + np.sqrt(1 - rho**2) * np.random.normal(0, 1, n_days)

    for t in range(1, n_days):
        cur_date = all_dates[t]
        # Inoculate a realistic market crash & vol spike during Feb-April 2020 (COVID shock)
        is_covid_shock = (cur_date >= pd.Timestamp("2020-02-20")) and (cur_date <= pd.Timestamp("2020-04-15"))
        is_covid_aftermath = (cur_date > pd.Timestamp("2020-04-15")) and (cur_date <= pd.Timestamp("2020-06-30"))

        eff_kappa = kappa * 0.7 if is_covid_shock else kappa
        eff_theta = 0.35 if is_covid_shock else (0.08 if is_covid_aftermath else theta)
        eff_mu = -1.20 if is_covid_shock else (0.45 if is_covid_aftermath else mu)

        vt = max(variances[t - 1], 1e-4)

        # Variance process (Euler discretization with full truncation)
        d_var = eff_kappa * (eff_theta - vt) * dt + xi * np.sqrt(vt * dt) * z2[t]
        variances[t] = max(vt + d_var, 1e-4)

        # Price process
        vol_t = np.sqrt(vt)
        d_spot = eff_mu * spots[t - 1] * dt + vol_t * spots[t - 1] * np.sqrt(dt) * z1[t]
        spots[t] = max(spots[t - 1] + d_spot, 100.0)

        # 3. India VIX formulation: Expected 30-day forward integrated variance + VRP premium
        # Under Heston: E[v_s] = theta + (v_t - theta)*exp(-kappa*(s-t))
        tau = 30.0 / 365.0
        exp_int_var = eff_theta + (variances[t] - eff_theta) * (1.0 - np.exp(-eff_kappa * tau)) / (eff_kappa * tau)
        fair_strike_vol = np.sqrt(max(exp_int_var, 1e-4)) * 100.0

        # Add VRP premium and small noise
        vix_t = fair_strike_vol + vrp_premium_vol_pts + np.random.normal(0, 0.3)
        vix_series[t] = np.clip(vix_t, 8.0, 95.0)

    # Initial day VIX
    vix_series[0] = np.clip(np.sqrt(variances[0]) * 100.0 + vrp_premium_vol_pts, 8.0, 95.0)

    # Build Cash DataFrame
    cash_df = pd.DataFrame(
        {
            "date": all_dates,
            "open": spots * (1.0 + np.random.normal(0, 0.002, n_days)),
            "high": spots * (1.0 + np.abs(np.random.normal(0, 0.005, n_days))),
            "low": spots * (1.0 - np.abs(np.random.normal(0, 0.005, n_days))),
            "close": spots,
            "is_synthetic": True,
        }
    )
    cash_df.attrs["is_synthetic"] = True
    cash_df.attrs["label"] = SYNTHETIC_LABEL

    # Build VIX DataFrame
    vix_df = pd.DataFrame(
        {
            "date": all_dates,
            "open": vix_series,
            "high": vix_series * 1.02,
            "low": vix_series * 0.98,
            "close": vix_series,
            "is_synthetic": True,
        }
    )
    vix_df.attrs["is_synthetic"] = True
    vix_df.attrs["label"] = SYNTHETIC_LABEL

    # 4. Generate Monthly Expiry Dates (Last Thursday of each month)
    monthly_expiries = []
    for ym, group in pd.DataFrame({"date": all_dates}).groupby(all_dates.to_period("M")):
        # Target last Thursday
        thursdays = group[group["date"].dt.weekday == 3]
        if not thursdays.empty:
            monthly_expiries.append(thursdays["date"].max())
        else:
            monthly_expiries.append(group["date"].max())

    monthly_expiries = pd.Series(monthly_expiries).sort_values().unique()

    # 5. Generate Options Bhavcopy Quotes for Monthly Cycles
    # We populate quotes for dates between ~35 days before expiry and expiry day
    r_f = 0.065
    records = []

    spot_lookup = dict(zip(cash_df["date"], cash_df["close"]))
    vix_lookup = dict(zip(vix_df["date"], vix_df["close"]))

    for exp in monthly_expiries:
        exp_dt = pd.to_datetime(exp)
        # Cycle window: 35 days before expiry to expiry
        cycle_dates = [d for d in all_dates if (exp_dt - d).days <= 35 and d <= exp_dt]

        for d in cycle_dates:
            s_t = spot_lookup[d]
            vix_t = vix_lookup[d]
            sigma_t = vix_t / 100.0
            t_days = max((exp_dt - d).days, 0)
            t_years = max(t_days / 365.0, 1e-4)

            # Center strike
            atm_k = round_strike(s_t, step=strike_step)
            strikes = [atm_k + i * strike_step for i in range(-num_strikes_each_side, num_strikes_each_side + 1)]

            for k in strikes:
                # Add a realistic volatility skew: puts have higher IV than calls
                moneyness = np.log(s_t / k)
                skew = -0.15 * moneyness
                vol_k = max(sigma_t + skew, 0.05)

                ce_price = float(bs_price(s_t, k, t_years, r_f, vol_k, option_type="CE"))
                pe_price = float(bs_price(s_t, k, t_years, r_f, vol_k, option_type="PE"))

                # Record CE
                records.append(
                    {
                        "date": d,
                        "symbol": "NIFTY",
                        "instrument": "OPTIDX",
                        "expiry": exp_dt,
                        "strike": float(k),
                        "option_type": "CE",
                        "open": ce_price,
                        "high": ce_price * 1.01,
                        "low": ce_price * 0.99,
                        "close": ce_price,
                        "settle_price": ce_price,
                        "contracts": 1000,
                        "open_interest": 50000,
                        "underlying_close": s_t,
                        "is_synthetic": True,
                    }
                )

                # Record PE
                records.append(
                    {
                        "date": d,
                        "symbol": "NIFTY",
                        "instrument": "OPTIDX",
                        "expiry": exp_dt,
                        "strike": float(k),
                        "option_type": "PE",
                        "open": pe_price,
                        "high": pe_price * 1.01,
                        "low": pe_price * 0.99,
                        "close": pe_price,
                        "settle_price": pe_price,
                        "contracts": 1000,
                        "open_interest": 50000,
                        "underlying_close": s_t,
                        "is_synthetic": True,
                    }
                )

    options_df = pd.DataFrame(records)
    options_df.attrs["is_synthetic"] = True
    options_df.attrs["label"] = SYNTHETIC_LABEL

    return cash_df, vix_df, options_df

