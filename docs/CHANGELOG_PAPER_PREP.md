# Paper Preparation Changelog

This changelog records correctness fixes, data changes, metric changes, and
pre-registered experiments. It is append-only.

## WP0 - Freeze

- Timestamp: 2026-12-17
- Baseline tag: `v0-audit`
- Baseline commit: `8060b755ee31804e72b1a96bffdfbaba36c1cc39`
- Baseline reports archived at `reports/archive_v0/`.
- Validation: `python -m pytest tests -v` passed, 47 tests.
- Final-holdout tuning remains prohibited until WP5 freeze is completed.
- Pre-registered hypotheses have not yet been registered.

### Baseline headline snapshot

No metrics were changed in WP0. The archived outputs remain the only values
under `v0-audit`; future work packages must report old-versus-new diffs for
headline metrics.

## WP1 - Correctness fixes

- Contract lot sizing now looks up by expiry date instead of entry date.
- 2025-12 expiry retains lot size 75; 2026-01-27 and later expiries use 65
  in the working schedule, with official NSE verification still marked
  UNVERIFIED until a circular is cited.
- 2026-12-01 raw bars are recorded in `reports/data_quality.md`; the VIX close
  is not presented as verified official data.
- Slippage is available as 0-, 2-, and 4-tick sensitivity levels.
- Validation: `python -m pytest tests -v` passed, 53 tests.

## WP2 - Real options pipeline

- Added `download_bhavcopy_date` and `download_bhavcopy_range` with SHA-256
  `MANIFEST.csv` caching and resume-by-cached-file behavior.
- Added parser coverage for legacy and UDiFF NSE F&O formats.
- NSE URL patterns and archive availability remain UNVERIFIED until download
  responses are logged by a real run.

## WP4 - Pre-registration

- Added `docs/PREREGISTRATION.md` with five fixed hypotheses H1-H5.
- Added the H5 fade feature with `[1, lagged VIX, negative Nifty, positive Nifty]`
  regression design.
- H4 remain the current negative/avoid residual sign.
- Threshold grid and no-real-holdout-tuning rule are fixed before real runs.
