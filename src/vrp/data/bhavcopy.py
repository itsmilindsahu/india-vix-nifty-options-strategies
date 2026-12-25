"""NSE F&O Bhavcopy Parser supporting both Legacy and Modern UDiFF formats."""

import io
import os
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


CANONICAL_COLUMNS = [
    "date",
    "symbol",
    "instrument",
    "expiry",
    "strike",
    "option_type",
    "open",
    "high",
    "low",
    "close",
    "settle_price",
    "contracts",
    "open_interest",
    "underlying_close",
]


def detect_bhavcopy_format(columns: List[str]) -> str:
    """Detect whether columns correspond to Legacy NSE Bhavcopy or modern UDiFF format."""
    cols_upper = [c.strip().upper() for c in columns]
    if "FININSTRMTP" in cols_upper or "TRADDT" in cols_upper or "XPRYDT" in cols_upper:
        return "udiff"
    if "INSTRUMENT" in cols_upper and ("EXPIRY_DT" in cols_upper or "TIMESTAMP" in cols_upper):
        return "legacy"
    raise ValueError(f"Unrecognized bhavcopy format with columns: {columns[:8]}...")


def parse_legacy_bhavcopy(
    df: pd.DataFrame,
    symbol_filter: str = "NIFTY",
    instrument_filter: str = "OPTIDX",
) -> pd.DataFrame:
    """Parse legacy NSE F&O bhavcopy (pre-July 2024 format)."""
    # Standardize column names to uppercase stripped
    df = df.copy()
    df.columns = [c.strip().upper() for c in df.columns]

    # Filter for target symbol and index options
    if "SYMBOL" in df.columns:
        df = df[df["SYMBOL"].str.strip().str.upper() == symbol_filter.upper()]
    if "INSTRUMENT" in df.columns:
        df = df[df["INSTRUMENT"].str.strip().str.upper() == instrument_filter.upper()]

    if df.empty:
        return pd.DataFrame(columns=CANONICAL_COLUMNS)

    # Date parsing
    date_col = "TIMESTAMP" if "TIMESTAMP" in df.columns else "TRADEDATE"
    date_series = pd.to_datetime(df[date_col], format="%d-%b-%Y", errors="coerce")
    if date_series.isna().all():
        date_series = pd.to_datetime(df[date_col], errors="coerce")

    expiry_series = pd.to_datetime(df["EXPIRY_DT"], format="%d-%b-%Y", errors="coerce")
    if expiry_series.isna().all():
        expiry_series = pd.to_datetime(df["EXPIRY_DT"], errors="coerce")

    # Settlement price fallback: if settle_pr is 0 or NaN, fallback to close
    settle = pd.to_numeric(df.get("SETTLE_PR", df.get("CLOSE", 0.0)), errors="coerce").fillna(0.0)
    close = pd.to_numeric(df.get("CLOSE", 0.0), errors="coerce").fillna(0.0)
    settle = np.where(settle > 0, settle, close)

    underlying_close = pd.to_numeric(
        df.get("UNDERLYING_VALUE", df.get("UNDRLYNG_PRIC", np.nan)), errors="coerce"
    )

    out = pd.DataFrame(
        {
            "date": date_series,
            "symbol": symbol_filter.upper(),
            "instrument": instrument_filter.upper(),
            "expiry": expiry_series,
            "strike": pd.to_numeric(df["STRIKE_PR"], errors="coerce"),
            "option_type": df["OPTION_TYP"].astype(str).str.strip().str.upper(),
            "open": pd.to_numeric(df["OPEN"], errors="coerce").fillna(0.0),
            "high": pd.to_numeric(df["HIGH"], errors="coerce").fillna(0.0),
            "low": pd.to_numeric(df["LOW"], errors="coerce").fillna(0.0),
            "close": close,
            "settle_price": settle,
            "contracts": pd.to_numeric(df.get("CONTRACTS", 0), errors="coerce").fillna(0).astype(int),
            "open_interest": pd.to_numeric(df.get("OPEN_INT", 0), errors="coerce").fillna(0).astype(int),
            "underlying_close": underlying_close,
        }
    )

    out = out.dropna(subset=["date", "expiry", "strike"])
    return out[CANONICAL_COLUMNS]


def parse_udiff_bhavcopy(
    df: pd.DataFrame,
    symbol_filter: str = "NIFTY",
    instrument_filter: str = "OPTIDX",
) -> pd.DataFrame:
    """Parse modern NSE UDiFF bhavcopy (post-July 2024 format)."""
    df = df.copy()
    col_map = {c.strip().upper(): c for c in df.columns}

    # Identify key columns case-insensitively
    def get_col(candidates: List[str]) -> Optional[str]:
        for c in candidates:
            if c.upper() in col_map:
                return col_map[c.upper()]
        return None

    inst_col = get_col(["FinInstrmTp", "Instrument", "FININSTRMTP"])
    symb_col = get_col(["TckrSymb", "TradgSymb", "Symbol", "TRADGSYMB"])
    trad_dt_col = get_col(["TradDt", "BizDt", "TRADDT"])
    xpry_dt_col = get_col(["XpryDt", "ExpiryDate", "XPRYDT"])
    strk_col = get_col(["StrkPric", "StrikePrice", "STRKPRIC"])
    opt_tp_col = get_col(["OptnTp", "OptionType", "OPTNTP"])
    open_col = get_col(["OpnPric", "Open", "OPNPRIC"])
    high_col = get_col(["HghPric", "High", "HGHPRIC"])
    low_col = get_col(["LwPric", "Low", "LWPRIC"])
    close_col = get_col(["ClsPric", "Close", "CLSPRIC"])
    settle_col = get_col(["SttlmPric", "SettlePrice", "STTLMPRIC"])
    vol_col = get_col(["TtlTradgVol", "Contracts", "TTLTRADGVOL"])
    oi_col = get_col(["OpnIntrst", "OpenInterest", "OPNINTRST"])
    und_col = get_col(["UndrlygPric", "FininstrmActlVal", "UnderlyingValue"])

    if inst_col is None or symb_col is None:
        raise ValueError("UDiFF bhavcopy is missing its instrument or trading-symbol column.")

    instrument_values = df[inst_col].astype(str).str.strip().str.upper()
    accepted_instruments = {instrument_filter.upper()}
    if instrument_filter.upper() == "OPTIDX":
        accepted_instruments.add("IDO")
    elif instrument_filter.upper() == "FUTIDX":
        accepted_instruments.add("IDF")
    df = df[instrument_values.isin(accepted_instruments)]

    symbols = df[symb_col].astype(str).str.strip().str.upper()
    if symb_col.strip().upper() == "TCKRSYMB":
        df = df[symbols == symbol_filter.upper()]
    else:
        symbol_pattern = rf"^{re.escape(symbol_filter.upper())}(?:$|\d)"
        df = df[symbols.str.contains(symbol_pattern, regex=True, na=False)]

    if df.empty:
        return pd.DataFrame(columns=CANONICAL_COLUMNS)

    date_series = pd.to_datetime(df[trad_dt_col], errors="coerce") if trad_dt_col else pd.NaT
    expiry_series = pd.to_datetime(df[xpry_dt_col], errors="coerce") if xpry_dt_col else pd.NaT

    close = pd.to_numeric(df[close_col] if close_col else 0.0, errors="coerce").fillna(0.0)
    settle = pd.to_numeric(df[settle_col] if settle_col else close, errors="coerce").fillna(0.0)
    settle = np.where(settle > 0, settle, close)

    opt_type_raw = df[opt_tp_col].fillna("").astype(str).str.strip().str.upper() if opt_tp_col else pd.Series("CE", index=df.index)
    # Map common representations: 'CALL'/'CE' -> 'CE', 'PUT'/'PE' -> 'PE'
    opt_type = opt_type_raw.map(lambda x: "CE" if "C" in x else ("PE" if "P" in x else x))

    underlying_close = pd.to_numeric(df[und_col] if und_col else np.nan, errors="coerce")
    strike = pd.to_numeric(df[strk_col] if strk_col else 0.0, errors="coerce")
    if instrument_filter.upper() == "FUTIDX":
        strike = strike.fillna(0.0)

    out = pd.DataFrame(
        {
            "date": date_series,
            "symbol": symbol_filter.upper(),
            "instrument": instrument_filter.upper(),
            "expiry": expiry_series,
            "strike": strike,
            "option_type": opt_type,
            "open": pd.to_numeric(df[open_col] if open_col else 0.0, errors="coerce").fillna(0.0),
            "high": pd.to_numeric(df[high_col] if high_col else 0.0, errors="coerce").fillna(0.0),
            "low": pd.to_numeric(df[low_col] if low_col else 0.0, errors="coerce").fillna(0.0),
            "close": close,
            "settle_price": settle,
            "contracts": pd.to_numeric(df[vol_col] if vol_col else 0, errors="coerce").fillna(0).astype(int),
            "open_interest": pd.to_numeric(df[oi_col] if oi_col else 0, errors="coerce").fillna(0).astype(int),
            "underlying_close": underlying_close,
        }
    )

    out = out.dropna(subset=["date", "expiry", "strike"])
    return out[CANONICAL_COLUMNS]


def load_bhavcopy_file(
    file_path: Union[str, Path],
    symbol_filter: str = "NIFTY",
    instrument_filter: str = "OPTIDX",
) -> pd.DataFrame:
    """Load and parse any NSE Bhavcopy (csv, zip) into canonical format."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Bhavcopy file not found: {path}")

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            csv_names = [f for f in z.namelist() if f.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV file found in archive: {path}")
            dfs = []
            for name in csv_names:
                with z.open(name) as f:
                    raw_df = pd.read_csv(f, low_memory=False)
                    fmt = detect_bhavcopy_format(list(raw_df.columns))
                    parsed = (
                        parse_legacy_bhavcopy(raw_df, symbol_filter, instrument_filter)
                        if fmt == "legacy"
                        else parse_udiff_bhavcopy(raw_df, symbol_filter, instrument_filter)
                    )
                    dfs.append(parsed)
            return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=CANONICAL_COLUMNS)
    else:
        raw_df = pd.read_csv(path, low_memory=False)
        fmt = detect_bhavcopy_format(list(raw_df.columns))
        return (
            parse_legacy_bhavcopy(raw_df, symbol_filter, instrument_filter)
            if fmt == "legacy"
            else parse_udiff_bhavcopy(raw_df, symbol_filter, instrument_filter)
        )

