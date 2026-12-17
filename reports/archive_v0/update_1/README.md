# Update 1 outputs

Run from the project root:

```shell
python -m pip install -e ".[dev]"
python -m vrp.experiments.new_filters --bootstrap-reps 1000
python -m pytest tests -v
```

The experiment reads `data/processed/` and the original Core 1 reports; it
writes only to this directory.

## Files

- `strategy_results.csv` and `heldout_comparison.csv`: net/gross P&L, costs,
  annualized return and volatility, Sharpe, drawdown, win rate and profit
  factor. `full_diagnostic_in_sample` is descriptive, not an OOS result.
- `consolidated_comparison.csv`: original Core 1 report rows alongside Update 1
  held-out and walk-forward OOS results.
- `trades_*.csv`: per-cycle signal decisions and trade records.
- `walkforward_*.csv`: expanding-window thresholds and test-fold results for
  each new filter.
- `selected_thresholds.csv`: final development-selected cutoffs; held-out data
  did not participate in selection.
- `statistical_tests.csv`: held-out paired HAC mean-return tests and stationary
  block-bootstrap confidence intervals versus always-sell, with Holm
  adjustment across the new filters.
- `regime_analysis.csv`: date-regime and VIX-regime results.
- `matched_volatility.csv`: held-out outcomes normalized post hoc to 5%
  annualized volatility; this does not model changed sizing or costs.
- `heldout_equity_drawdowns.png`, `strategy_comparison.png`, and
  `matched_volatility_comparison.png`: comparison figures.
- `gifs/`: four animated historical explainers for the trade lifecycle,
  held-out equity/drawdown, divergence entry decisions, and risk/return
  comparison. They replay the backtest; they are not live market feeds.
- `experiment_metadata.json`: data provenance, split, regularization and
  validation rules.
- `RESEARCH_REPORT.md`: conclusions and interpretation.

India VIX and Nifty are historical observations; every option premium used here
is a Black-Scholes simulation, not an actual NSE option quote or fill. Existing
capital, expiry framework, sizing, and cost assumptions are retained.
