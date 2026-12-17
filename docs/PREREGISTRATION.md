# Pre-registration

Timestamp: 2026-12-17
Commit: to be set before real-filter freeze
Status: HYPOTHESES FIXED BEFORE REAL-DATA FILTER TESTING

No parameter or strategy selection may use real-premium final-holdout outcomes
after this document is committed. At most five timing hypotheses are evaluated.

## Shared rules

- Development/real premium split: threshold selection is prohibited on the last
  24 real-premium cycles until freeze.
- Candidate quantile grid: 15th, 30th, 45th, 60th, and 75th percentiles.
- Rule: trade if the standardized feature clears the selected threshold;
  otherwise skip.
- Threshold metric: net Sharpe on development or simulated-premium data only.
- Primary metric: held-out net P&L and excess P&L versus always-sell, with HAC
  Newey-West inference and Holm adjustment across the five hypotheses.
- Negative-result rule: if the real base and all five hypotheses are
  insignificant, stop and publish a measurement/negative-result paper.

## H1 - VIX z-score

Trade when trailing VIX z-score clears the selected quantile threshold.

## H2 - Ridge predicted VRP

Trade when the matured-training Ridge predicted VRP clears the selected
quantile threshold.

## H3 - VIX momentum 5d

Trade when five-day VIX momentum change is favorable (avoid rising VIX).

## H4 - VIX-Nifty divergence "avoid"

Trade according to the current negative standardized asymmetric residual
signal: avoid selling after VIX over-reacts to Nifty movement.

## H5 - VIX-Nifty divergence "fade"

Trade according to the positive standardized residual:

`residual / residual_std`

The residual uses a rolling asymmetric regression:

`VIX return ~ [1, VIX lag, max(Nifty negative return, 0), max(Nifty positive return, 0)]`

This adds the note-prescribed lagged VIX level term and tests the opposite
fade hypothesis. No stop-go rule may be changed after real holdout outcomes.
