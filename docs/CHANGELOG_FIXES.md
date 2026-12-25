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
