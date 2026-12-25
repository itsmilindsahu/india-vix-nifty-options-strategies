"""Black-Scholes analytical pricing and implied volatility module for synthetic data and sanity checks."""

from typing import Union
import numpy as np
from scipy.stats import norm


def bs_price(
    spot: Union[float, np.ndarray],
    strike: Union[float, np.ndarray],
    time_to_expiry: Union[float, np.ndarray],
    risk_free_rate: Union[float, np.ndarray],
    volatility: Union[float, np.ndarray],
    option_type: str = "CE",
) -> Union[float, np.ndarray]:
    """
    Vectorized Black-Scholes European option pricing formula.
    option_type: 'CE' for Call, 'PE' for Put.
    """
    s = np.asarray(spot, dtype=np.float64)
    k = np.asarray(strike, dtype=np.float64)
    t = np.maximum(np.asarray(time_to_expiry, dtype=np.float64), 1e-6)
    r = np.asarray(risk_free_rate, dtype=np.float64)
    sigma = np.maximum(np.asarray(volatility, dtype=np.float64), 1e-4)

    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)

    opt = option_type.upper()
    if opt in ("CE", "CALL", "C"):
        price = s * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)
    elif opt in ("PE", "PUT", "P"):
        price = k * np.exp(-r * t) * norm.cdf(-d2) - s * norm.cdf(-d1)
    else:
        raise ValueError(f"Invalid option_type: {option_type}. Must be 'CE' or 'PE'.")

    return np.maximum(price, 0.0)


def black76_price(
    forward: Union[float, np.ndarray],
    strike: Union[float, np.ndarray],
    time_to_expiry: Union[float, np.ndarray],
    risk_free_rate: Union[float, np.ndarray],
    volatility: Union[float, np.ndarray],
    option_type: str = "CE",
) -> Union[float, np.ndarray]:
    """Vectorized Black-76 European option price using a forward/futures price."""
    f = np.asarray(forward, dtype=np.float64)
    k = np.asarray(strike, dtype=np.float64)
    t = np.maximum(np.asarray(time_to_expiry, dtype=np.float64), 1e-6)
    r = np.asarray(risk_free_rate, dtype=np.float64)
    sigma = np.maximum(np.asarray(volatility, dtype=np.float64), 1e-4)
    disc = np.exp(-r * t)

    d1 = (np.log(f / k) + 0.5 * sigma**2 * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)

    opt = option_type.upper()
    if opt in ("CE", "CALL", "C"):
        price = disc * (f * norm.cdf(d1) - k * norm.cdf(d2))
    elif opt in ("PE", "PUT", "P"):
        price = disc * (k * norm.cdf(-d2) - f * norm.cdf(-d1))
    else:
        raise ValueError(f"Invalid option_type: {option_type}. Must be 'CE' or 'PE'.")

    return np.maximum(price, 0.0)


def bs_greeks(
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    volatility: float,
    option_type: str = "CE",
) -> dict:
    """Compute BS Greeks for a single contract."""
    t = max(time_to_expiry, 1e-6)
    sigma = max(volatility, 1e-4)
    s = float(spot)
    k = float(strike)
    r = float(risk_free_rate)

    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)

    nd1 = norm.cdf(d1)
    np_d1 = norm.pdf(d1)

    opt = option_type.upper()
    if opt in ("CE", "CALL", "C"):
        delta = nd1
        theta = (- (s * np_d1 * sigma) / (2 * np.sqrt(t))
                 - r * k * np.exp(-r * t) * norm.cdf(d2)) / 365.0
    else:
        delta = nd1 - 1.0
        theta = (- (s * np_d1 * sigma) / (2 * np.sqrt(t))
                 + r * k * np.exp(-r * t) * norm.cdf(-d2)) / 365.0

    gamma = np_d1 / (s * sigma * np.sqrt(t))
    vega = (s * np.sqrt(t) * np_d1) / 100.0  # per 1% vol change

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "theta": float(theta),
        "vega": float(vega),
    }


def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float = 0.065,
    option_type: str = "CE",
    tol: float = 1e-5,
    max_iter: int = 100,
) -> float:
    """Find implied volatility using Newton-Raphson with bisection fallback."""
    if price <= 0:
        return 0.0

    t = max(time_to_expiry, 1e-6)
    # Intrinsic value bounds
    disc_k = strike * np.exp(-risk_free_rate * t)
    intrinsic = max(spot - disc_k, 0.0) if option_type.upper() in ("CE", "CALL") else max(disc_k - spot, 0.0)
    if price <= intrinsic:
        return 1e-4

    # Initial guess via Brenner-Subrahmanyam approximation
    vol = np.sqrt(2 * np.pi / t) * (price / spot)
    vol = max(0.05, min(vol, 3.0))

    # Newton-Raphson
    for _ in range(max_iter):
        p = bs_price(spot, strike, t, risk_free_rate, vol, option_type)
        diff = p - price
        if abs(diff) < tol:
            return float(vol)

        d1 = (np.log(spot / strike) + (risk_free_rate + 0.5 * vol**2) * t) / (vol * np.sqrt(t))
        vega = spot * np.sqrt(t) * norm.pdf(d1)
        if vega < 1e-8:
            break
        vol = vol - diff / vega
        if vol <= 0.001 or vol > 5.0:
            break

    # Bisection fallback
    low, high = 0.01, 5.0
    for _ in range(50):
        mid = (low + high) / 2.0
        p = bs_price(spot, strike, t, risk_free_rate, mid, option_type)
        if abs(p - price) < tol:
            return float(mid)
        if p > price:
            high = mid
        else:
            low = mid

    return float(mid)

