# Fix and rerun changelog

## P0.1: expiry-specific lot sizes

The original 24-cycle NSE report applies lot size 75 to every cycle. The
following values are only the task's rough lot-only rescaling sanity checks;
they do not include the calendar or STT fixes and are not regenerated results.

| Strategy | Before (INR) | Lot-only estimate (INR) |
|---|---:|---:|
| Always sell | 105,029 | ~65,900 |
| Filtered | -45,857 | ~-21,200 |
| VIX scaled | 417,371 | ~247,700 |
| Iron condor | -86,379 | ~-98,100 |
| VIX-Nifty divergence | 559,785 | ~447,800 |

NSE circulars confirm the monthly contract transition boundaries cited in
`config/data.yaml`: 2015, 2021, April 2024, February 2025, and January 2026.
The full report will be recorded after P0.2-P0.4 have been fixed and rerun.

## P0.2: scheduled monthly expiry identification

`ExpiryCalendar` now selects the scheduled monthly expiry weekday, rolls a
holiday back using observed trading sessions, and requires a matching NIFTY
futures expiry when futures data is available. The simulated and NSE paths use
the same shared calendar and entry-date pairing, with an overlap assertion.
For April 2025 this selects Apr 24; Apr 30 remains a weekly expiry. NSE
FAOP66938's proposed Monday change was deferred by FAOP67338, and the later
Tuesday rule applies from September 2025. The 64 cached bhavcopies include the
corrected March 25, 2025 entry session. P&L movement will be reported after the
full P0 rerun.

## P0.3: effective-dated STT

The schedule now ends the 0.10% sale / 0.125% exercise rates on 2026-03-31
and starts 0.15% for both on 2026-04-01. Entry charges use the entry-date
schedule; exercise STT uses the expiry-date schedule. An unmatched date now
raises. The 2026 rate is cited to the NSE tax schedule page. Headline P&L
movement will be reported after the full P0 rerun.

## P0.4: mode-isolated reproducible reports

Added `make real-comparison` to rebuild real-options and matched Black-Scholes
outputs in separate processed/report directories. The runner uses the frozen
Core 1 and Update 1 thresholds, validates each input's data mode, matches cycles
by ID, and writes input/config/output hashes plus the Git commit to a manifest.
The 24-cycle NSE signal analysis is explicitly exploratory and uses thresholds
frozen from simulated-premium development data. The regenerated metric changes
will be filled in after running the target.

## P1.1: fixed-capital returns and Sharpe definitions

Cycle returns now add against the fixed initial capital, and drawdown includes
initial capital as the first peak. Reports expose option-P&L Sharpe with no
risk-free subtraction and collateral-excess Sharpe with 6.5% annual yield on
unreserved capital less a 6.5% annual risk-free rate. The margin proxy is 20%
of underlying notional; no separate debit financing charge is modeled.

## P1.2: scaled Ridge forecast

The walk-forward Ridge now fits a `StandardScaler` and Ridge pipeline on each
training window only. The count of Direct VRP skips will be recorded with the
rerun metrics.
