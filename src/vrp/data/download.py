"""Download real daily India VIX and Nifty 50 data from Yahoo Finance."""

from __future__ import annotations

import csv
import hashlib
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd
import requests

from vrp.data.validate import drop_incomplete_latest_bar

logger = logging.getLogger(__name__)

TICKERS = {"vix": "^INDIAVIX", "nifty": "^NSEI"}
START_DATE = "2008-03-01"
OHLC_COLUMNS = ("Open", "High", "Low", "Close")


class MarketDataDownloadError(RuntimeError):
    """Raised when one or more requested Yahoo Finance series cannot be downloaded."""


def _normalize_yfinance_frame(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if frame.empty:
        raise ValueError(f"Yahoo Finance returned no rows for {ticker}")

    if isinstance(frame.columns, pd.MultiIndex):
        selected = {}
        for price_column in OHLC_COLUMNS:
            matches = [
                column
                for column in frame.columns
                if price_column in [str(part) for part in column]
                and ticker in [str(part) for part in column]
            ]
            if not matches:
                matches = [
                    column for column in frame.columns
                    if price_column in [str(part) for part in column]
                ]
            if matches:
                selected[price_column] = frame[matches[0]]
        frame = pd.DataFrame(selected, index=frame.index)

    missing = [column for column in OHLC_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Yahoo Finance data for {ticker} is missing columns: {missing}")

    normalized = frame.loc[:, list(OHLC_COLUMNS)].copy()
    normalized.index = pd.DatetimeIndex(pd.to_datetime(normalized.index)).tz_localize(None)
    normalized.index.name = "Date"
    normalized = normalized.reset_index()
    normalized = normalized.rename(columns={normalized.columns[0]: "Date"})
    normalized["Date"] = normalized["Date"].dt.strftime("%Y-%m-%d")
    for column in OHLC_COLUMNS:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    normalized = normalized.dropna(subset=["Date", "Close"]).sort_values("Date")
    if normalized.empty:
        raise ValueError(f"Yahoo Finance returned no usable close prices for {ticker}")
    return normalized.reset_index(drop=True)


def download_market_data(
    raw_dir: Path | str,
    sample_dir: Path | str | None = None,
) -> Dict[str, pd.DataFrame]:
    """Download 2008-03-to-current daily data and optionally write trailing samples."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise MarketDataDownloadError(
            "yfinance is not installed; install dependencies from requirements.txt"
        ) from exc

    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    sample_path = Path(sample_dir) if sample_dir is not None else None
    if sample_path is not None:
        sample_path.mkdir(parents=True, exist_ok=True)

    downloaded: Dict[str, pd.DataFrame] = {}
    end_date = (date.today() + timedelta(days=1)).isoformat()
    sample_start = (date.today() - timedelta(days=365 * 3)).isoformat()

    for series_name, ticker in TICKERS.items():
        try:
            frame = yf.download(
                ticker,
                start=START_DATE,
                end=end_date,
                interval="1d",
                auto_adjust=False,
                progress=False,
                multi_level_index=False,
            )
            normalized = _normalize_yfinance_frame(frame, ticker)
            cleaned = drop_incomplete_latest_bar(
                normalized.rename(
                    columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close"}
                )
            )
            normalized = cleaned.rename(
                columns={"date": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close"}
            )
        except Exception as exc:
            raise MarketDataDownloadError(
                f"Could not download {ticker} daily history: {exc}"
            ) from exc

        filename = "vix_daily.csv" if series_name == "vix" else "nifty50_daily.csv"
        normalized.to_csv(raw_path / filename, index=False)
        if sample_path is not None:
            sample = normalized[normalized["Date"] >= sample_start]
            sample.to_csv(sample_path / filename, index=False)

        logger.info(
            "Downloaded %s (%s): %d rows, %s to %s",
            series_name,
            ticker,
            len(normalized),
            normalized["Date"].iloc[0],
            normalized["Date"].iloc[-1],
        )
        downloaded[series_name] = normalized

    return downloaded


def _bhavcopy_urls(trade_date: pd.Timestamp) -> Iterable[str]:
    """Return likely NSE archive URLs, ordered from UDiFF to legacy."""
    dt = pd.Timestamp(trade_date).normalize()
    yyyymmdd = dt.strftime("%Y%m%d")
    ddmonyyyy = dt.strftime("%d%b%Y")
    mon_upper = dt.strftime("%b").upper()
    if dt >= pd.Timestamp("2024-07-01"):
        yield f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{yyyymmdd}_F_0000.csv.zip"
    yield f"https://archives.nseindia.com/content/historical/DERIVATIVES/{dt.year}/{mon_upper}/fo{ddmonyyyy}bhav.csv.zip"


def download_bhavcopy_date(
    trade_date: pd.Timestamp | str,
    raw_dir: Path | str,
    timeout_seconds: int = 30,
) -> Optional[Path]:
    """Download one NSE bhavcopy archive and append an integrity manifest row."""
    dt = pd.Timestamp(trade_date).normalize()
    dest_dir = Path(raw_dir) / "bhavcopy"
    dest_dir.mkdir(parents=True, exist_ok=True)
    manifest = dest_dir / "MANIFEST.csv"

    for url in _bhavcopy_urls(dt):
        filename = url.rsplit("/", 1)[-1]
        target = dest_dir / filename
        if target.exists():
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            _append_bhavcopy_manifest(manifest, dt, url, digest, "cached")
            return target
        try:
            response = requests.get(
                url,
                timeout=timeout_seconds,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if response.status_code != 200:
                continue
            payload = response.content
            if not payload:
                continue
            target.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            _append_bhavcopy_manifest(manifest, dt, url, digest, "downloaded")
            return target
        except requests.RequestException as exc:
            logger.warning("Bhavcopy download failed for %s: %s", dt.date(), exc)
    return None


def _append_bhavcopy_manifest(
    manifest: Path,
    trade_date: pd.Timestamp,
    url: str,
    sha256: str,
    status: str,
) -> None:
    fields = ["date", "url", "sha256", "status", "downloaded_at"]
    exists = manifest.exists()
    with manifest.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "date": trade_date.strftime("%Y-%m-%d"),
            "url": url,
            "sha256": sha256,
            "status": status,
            "downloaded_at": pd.Timestamp.now(tz="UTC").isoformat(),
        })


def download_bhavcopy_range(
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    raw_dir: Path | str,
) -> pd.DataFrame:
    """Download trading-day archives over an inclusive date range."""
    start_dt = pd.Timestamp(start).normalize()
    end_dt = pd.Timestamp(end).normalize()
    rows = []
    for dt in pd.bdate_range(start_dt, end_dt):
        try:
            path = download_bhavcopy_date(dt, raw_dir)
            rows.append({
                "date": dt.strftime("%Y-%m-%d"),
                "downloaded": path is not None,
                "path": str(path) if path else "",
            })
        except Exception as exc:
            logger.warning("Could not process bhavcopy date %s: %s", dt.date(), exc)
            rows.append({
                "date": dt.strftime("%Y-%m-%d"),
                "downloaded": False,
                "path": str(exc),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    root = Path(__file__).resolve().parents[3]
    download_market_data(root / "data" / "raw", root / "data" / "sample")
