# Market Data Quality Report

## Raw market bars

The cached Yahoo-derived raw files end at 2026-12-01:

| Series | Last cached date | Last close | Status |
|---|---|---:|---|
| Nifty 50 | 2026-12-01 | 25,893.25 | Verify against official NSE closing data |
| India VIX | 2026-12-01 | 15.7725 | Looks intraday-like in the audit and requires official verification |

The 2026-12-01 VIX close has been left in the current raw file. No
`UNVERIFIED` fact should be represented as a confirmed official close.

## Required actions

1. Compare each raw VIX/Nifty close with official NSE or CBOE/NSE source data.
2. Drop or flag incomplete/latest bars instead of silently including them.
3. Record source URL, download timestamp, and SHA-256 for each raw file.
4. Use the official NSE holiday and monthly expiry calendar for all runs.

## Current implementation

- Duplicate dates, null dates, null closes, and out-of-range VIX values are
  checked by `validate_vix_series`.
- Duplicate dates and non-positive Nifty closes are checked by
  `validate_cash_series`.
- The latest bar can be dropped when required OHLC columns are incomplete or
  non-positive by `drop_incomplete_latest_bar`.
- NSE bhavcopy validation checks primary keys, negative prices, expiry
  ordering, and ATM put-call parity.
