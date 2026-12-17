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
