"""Download official NSE F&O bhavcopy ZIPs for monthly cycle boundaries (2015-2024).

Uses the shared ExpiryCalendar rules to identify only the required monthly entry,
entry+1, and expiry trading days so we fetch ~260 ZIPs instead of ~2,900.
Skips files that already exist locally (resumable).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vrp.data.calendar import monthly_entry_dates, monthly_expiry_dates

UDIFF_CUTOFF = pd.Timestamp("2024-07-08")


def _url_and_name(dt: pd.Timestamp) -> tuple[str, str]:
    if dt >= UDIFF_CUTOFF:
        name = f"BhavCopy_NSE_FO_0_0_0_{dt:%Y%m%d}_F_0000.csv.zip"
        url = f"https://nsearchives.nseindia.com/content/fo/{name}"
    else:
        mon = dt.strftime("%b").upper()
        name = f"fo{dt:%d}{mon}{dt:%Y}bhav.csv.zip"
        url = f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{dt:%Y}/{mon}/{name}"
    return url, name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-month", default="2015-01")
    parser.add_argument("--end-month", default="2024-11")
    parser.add_argument("--sleep", type=float, default=0.2)
    args = parser.parse_args()

    with open(ROOT / "config" / "data.yaml", encoding="utf-8") as f:
        dcfg = yaml.safe_load(f)
    rules = dcfg.get("monthly_expiry_rules")

    cash = pd.read_csv(ROOT / "data" / "raw" / "nifty50_daily.csv")
    dcol = [c for c in cash.columns if "date" in c.lower()][0]
    all_dates = pd.DatetimeIndex(sorted(pd.to_datetime(cash[dcol]).dropna().unique()))
    all_dates = all_dates[(all_dates >= "2014-12-01") & (all_dates <= "2024-12-05")]
    date_list = list(all_dates)
    idx_map = {d: i for i, d in enumerate(date_list)}

    expiries = monthly_expiry_dates(all_dates, rules)
    pairs = monthly_entry_dates(all_dates, expiries, target_offset_days=30)

    needed: set[pd.Timestamp] = set()
    kept_cycles = 0
    for exp_dt, ent_dt in pairs:
        cid = exp_dt.strftime("%Y-%m")
        if args.start_month <= cid <= args.end_month:
            kept_cycles += 1
            needed.add(ent_dt)
            needed.add(exp_dt)
            i = idx_map.get(ent_dt)
            if i is not None and i + 1 < len(date_list):
                needed.add(date_list[i + 1])

    out_dir = ROOT / "data" / "raw" / "bhavcopy"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = sorted(d for d in needed if d < pd.Timestamp("2024-11-26"))
    print(f"Target cycles {args.start_month}..{args.end_month}: {kept_cycles}")
    print(f"Unique bhavcopy dates to ensure present: {len(targets)}")

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "*/*",
            "Referer": "https://www.nseindia.com/all-reports-derivatives",
        }
    )
    try:
        session.get("https://www.nseindia.com", timeout=10)
    except Exception:
        pass

    downloaded = 0
    skipped = 0
    failed: list[str] = []

    for idx, dt in enumerate(targets, 1):
        url, name = _url_and_name(dt)
        dest = out_dir / name
        if dest.is_file() and dest.stat().st_size > 1000:
            skipped += 1
            continue
        ok = False
        for attempt in range(3):
            try:
                resp = session.get(url, timeout=20)
                if resp.status_code == 200 and len(resp.content) > 1000 and resp.content[:2] == b"PK":
                    dest.write_bytes(resp.content)
                    downloaded += 1
                    ok = True
                    break
                if resp.status_code == 404:
                    break
                time.sleep(0.8 * (attempt + 1))
            except Exception:
                time.sleep(0.8 * (attempt + 1))
        if not ok:
            failed.append(f"{dt:%Y-%m-%d} ({url})")
        if idx % 25 == 0 or idx == len(targets):
            print(f"[{idx}/{len(targets)}] downloaded={downloaded} skipped={skipped} failed={len(failed)}")
        if args.sleep > 0:
            time.sleep(args.sleep)

    print(f"DONE: downloaded={downloaded}, skipped={skipped}, failed={len(failed)}")
    if failed:
        fail_log = out_dir / "missing_downloads.txt"
        fail_log.write_text("\n".join(failed) + "\n", encoding="utf-8")
        print(f"Failed URLs saved to: {fail_log}")


if __name__ == "__main__":
    main()
