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
