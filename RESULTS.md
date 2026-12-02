# Core 1 Nifty VRP Backtest Results

> **Mode: `simulated_bs` — SIMULATED PREMIUMS - not NSE prices.**  
> India VIX and Nifty inputs are historical observations. Option premiums are
> Black-Scholes estimates, not NSE bhavcopy prices. Fills and margin are modeled.

## Data and evaluation

- 4,576 common daily VIX/Nifty observations, 2008-03-03 through 2026-12-01.
- 89,490 generated option quote rows for simulated premiums.
- 200 development monthly cycles; 24 final held-out cycles, 2024-12 through
  2026-11. Thresholds were selected on development data only.
- Starting capital: INR 5,000,000. Returns and drawdowns use fixed capital.
- Costs after October 2024 and the configured lot-size schedule are unconfirmed.
  Treat net results as provisional.

## Full-period strategy comparison

| Strategy | Executed / skipped | Gross P&L (INR) | Costs (INR) | Net P&L (INR) | Net ann. return | Net volatility | Net Sharpe | Net max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Straddle: always sell | 225 / 0 | 704,165.25 | 31,061.45 | 673,103.80 | 0.65% | 3.71% | -1.51 | -9.66% |
| Straddle: filtered | 156 / 69 | 190,297.10 | 22,005.13 | 168,291.98 | 0.12% | 3.33% | -1.84 | -9.66% |
| Straddle: VIX scaled | 225 / 0 | 5,159,505.90 | 136,059.88 | 5,023,446.02 | 2.70% | 21.77% | -0.04 | -52.58% |
| Iron condor: always sell | 225 / 0 | 480,443.52 | 35,953.44 | 444,490.09 | 0.46% | 1.50% | -3.89 | -4.09% |

## Final held-out comparison (24 cycles)

| Strategy / benchmark | Executed / skipped | Net P&L (INR) | Net ann. return | Net volatility | Net Sharpe | Net max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| Straddle: always sell | 24 / 0 | 339,088.42 | 3.19% | 7.11% | -0.41 | -5.61% |
| Straddle: filtered, selected thresholds | 20 / 4 | 176,966.37 | 1.56% | 6.66% | -0.68 | -8.27% |
| Straddle: VIX scaled | 24 / 0 | 1,540,964.87 | 8.35% | 36.94% | 0.25 | -31.61% |
| Iron condor: always sell | 24 / 0 | 8,664.42 | 0.03% | 3.56% | -1.75 | -4.09% |
| Cash (0% return benchmark) | — | 0.00 | 0.00% | 0.00% | 0.00 | 0.00% |

## Conclusion

The filtered straddle and iron condor did **not** beat always-sell on the final
held-out period. On risk-adjusted performance, only VIX-scaled beat cash
(Sharpe 0.25 versus 0.00); always-sell (-0.41), filtered (-0.68), and the
condor (-1.75) did not. The filtered straddle and condor also underperformed
always-sell on both net annualized return and Sharpe. The VIX-scaled straddle
**did** beat always-sell on both measures (8.35% net annual return and 0.25
Sharpe versus 3.19% and -0.41), but its 31.61% maximum drawdown and 36.94%
annualized volatility are substantial. All strategies had positive nominal
net returns in this holdout; the condor's was only 0.03%. It is not accurate to
say every strategy failed out of sample.

Over the full sample, every strategy's net Sharpe was negative. The VIX-scaled
straddle had the highest net annualized return, but also a 52.58% maximum
drawdown. The 24-cycle held-out result is short, uses simulated premiums, and
depends on unconfirmed post-October-2024 costs and lot sizes. It is not evidence
of executable performance.

The generated comparison tables, fold results, and provenance are in
[`reports/strategy_comparison.csv`](reports/strategy_comparison.csv),
[`reports/held_out_comparison.csv`](reports/held_out_comparison.csv),
[`reports/walkforward_folds.csv`](reports/walkforward_folds.csv), and
[`reports/summary.json`](reports/summary.json). The variance formula and
no-look-ahead rules are documented in [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md).
