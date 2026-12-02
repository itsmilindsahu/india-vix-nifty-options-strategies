"""Data loaders for India VIX, Nifty 50 Cash index, and master dataset builder."""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)


def load_india_vix(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load historical India VIX daily data.
    Expected columns from NSE: Date, Open, High, Low, Close (or Prev. Close).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"India VIX data file not found at: {path}")

    df = pd.read_csv(path)
    col_map = {c.strip().upper(): c for c in df.columns}

    date_col = next((col_map[c] for c in ["DATE", "TIMESTAMP", "TRADEDATE"] if c in col_map), None)
    if not date_col:
        raise ValueError(f"Date column not found in VIX file. Columns: {list(df.columns)}")

    df["date"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    open_col = col_map.get("OPEN", col_map.get("OPEN_PRIC", None))
    high_col = col_map.get("HIGH", col_map.get("HIGH_PRIC", None))
    low_col = col_map.get("LOW", col_map.get("LOW_PRIC", None))
    close_col = col_map.get("CLOSE", col_map.get("CLOSE_PRIC", None))

    out = pd.DataFrame(
        {
            "date": df["date"],
            "open": pd.to_numeric(df[open_col] if open_col else df[close_col], errors="coerce"),
            "high": pd.to_numeric(df[high_col] if high_col else df[close_col], errors="coerce"),
            "low": pd.to_numeric(df[low_col] if low_col else df[close_col], errors="coerce"),
            "close": pd.to_numeric(df[close_col], errors="coerce"),
        }
    )
    out = out.dropna(subset=["close"])
    out["is_synthetic"] = False
    return out


def load_nifty_cash(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load historical Nifty 50 Cash daily data.
    Expected columns from niftyindices.com: Date, Open, High, Low, Close, Shares Traded, Turnover (Rs. Cr)
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Nifty 50 cash file not found at: {path}")

    df = pd.read_csv(path)
    col_map = {c.strip().upper(): c for c in df.columns}

    date_col = next((col_map[c] for c in ["DATE", "TIMESTAMP", "TRADE_DATE", "TRADEDATE"] if c in col_map), None)
    if not date_col:
        raise ValueError(f"Date column not found in Nifty cash file. Columns: {list(df.columns)}")

    df["date"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    close_col = col_map.get("CLOSE", col_map.get("CLOSE_PRIC", col_map.get("CLOSING_VALUE", None)))
    if not close_col:
        raise ValueError(f"Close column not found in Nifty cash file. Columns: {list(df.columns)}")

    open_col = col_map.get("OPEN", close_col)
    high_col = col_map.get("HIGH", close_col)
    low_col = col_map.get("LOW", close_col)

    out = pd.DataFrame(
        {
            "date": df["date"],
            "open": pd.to_numeric(df[open_col], errors="coerce"),
            "high": pd.to_numeric(df[high_col], errors="coerce"),
            "low": pd.to_numeric(df[low_col], errors="coerce"),
            "close": pd.to_numeric(df[close_col], errors="coerce"),
        }
    )
    out = out.dropna(subset=["close"])
    out["is_synthetic"] = False
    return out


def fetch_nse_url_gracefully(
    url: str,
    headers: Optional[dict] = None,
    timeout_sec: int = 5,
    max_retries: int = 2,
) -> Optional[bytes]:
    """
    Best-effort HTTP downloader with custom headers and timeout.
    Returns None gracefully upon any error, blocking, or non-200 status.
    Does NOT hang or throw unhandled exceptions.
    """
    default_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
    }
    req_headers = {**default_headers, **(headers or {})}

    session = requests.Session()
    for attempt in range(max_retries + 1):
        try:
            response = session.get(url, headers=req_headers, timeout=timeout_sec)
            if response.status_code == 200:
                return response.content
            logger.warning("HTTP %d for URL %s (attempt %d/%d)", response.status_code, url, attempt + 1, max_retries + 1)
        except Exception as e:
            logger.warning("Failed to fetch %s: %s (attempt %d/%d)", url, e, attempt + 1, max_retries + 1)
    return None

