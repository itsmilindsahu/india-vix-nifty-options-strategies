# Update 1 – New Filters for Core 1 (VRP Strategy)

## Executive summary

Eight new entry filters were tested on the existing monthly short-ATM-straddle
strategy. The original INR 5,000,000 fixed capital, expiry framework, lot
sizing, cost schedule and option construction were retained. Signals change
whether a baseline trade is taken, not the underlying strategy.

The 24-cycle held-out results favor the asymmetric VIX–Nifty divergence filter
on this sample: net P&L INR 770,833, annualized return 7.89%, volatility 4.30%,
Sharpe 0.32 and maximum drawdown -2.32%. The 5-day VIX momentum and downside
filters also reduced realized volatility and drawdown relative to always-sell.
However, **none of the new filters’ improvements over always-sell is
statistically supported** by the held-out HAC tests after Holm correction. The
held-out sample is small, so these results are exploratory rather than
confirmatory.

## Data, split and method

- 4,576 common daily Nifty/VIX observations from 2008-03-03 to 2026-12-01.
- 89,490 option quote rows, all tagged `simulated_bs`.
- Historical India VIX and Nifty inputs; Black-Scholes premiums generated with
  India VIX. They are **not actual NSE historical option prices**.
- Development: 200 cycles through 2024-10. One cycle is excluded at the
  development/holdout boundary. Held-out: 24 cycles, 2024-12 to 2026-11.
- Threshold candidates are development signal quantiles and are selected by
  net Sharpe on development data only. Held-out observations are not used to
  set cutoffs.
- Walk-forward checks use expanding training windows, 12-cycle test blocks,
  and require training expiry before the first test entry.
- Direct VRP forecasts use matured 30-calendar-day targets. The combined model
  is StandardScaler + Ridge (alpha 10), trained only on matured historical
  monthly VRP labels.
- VIX regimes use fixed boundaries (<15, 15–25, >=25). Date regimes are
  pre-COVID, COVID shock, post-COVID/pre-SEBI framework, and post-SEBI
  framework.

The matched-volatility comparison rescales observed held-out net returns
post hoc to 5% annualized volatility. It is not a new position-sizing
backtest and does not recompute costs, margin or fills.

## Held-out comparison

Net win rate is among executed cycles. Returns and drawdown use the original
fixed-capital convention. The official selected-threshold Core 1 comparison is
reproduced from its published held-out report; the fixed-threshold full-period
filtered result remains separately available in the inherited original report.

| Strategy / filter | Net P&L (INR) | Ann. return | Ann. vol. | Sharpe | Max DD | Win rate |
|---|---:|---:|---:|---:|---:|---:|
| Core 1 always-sell | 339,088 | 3.19% | 7.11% | -0.41 | -5.61% | 66.7% |
| Core 1 selected z-score OR Ridge filter | 176,966 | 1.56% | 6.66% | -0.68 | -8.27% | 65.0% |
| Core 1 VIX-scaled straddle | 1,540,965 | 8.35% | 36.94% | 0.25 | -31.61% | 66.7% |
| Core 1 iron condor | 8,664 | 0.03% | 3.56% | -1.75 | -4.09% | 79.2% |
| Core 1 z-score only (configured z > 0.5) | -143,685 | -1.59% | 5.73% | -1.35 | -7.07% | 62.5% |
| Core 1 Ridge VRP only (configured prediction > 0.002) | 277,732 | 2.78% | 2.49% | -1.42 | -1.13% | 66.7% |
| New: direct VRP prediction | 339,088 | 3.19% | 7.11% | -0.41 | -5.61% | 66.7% |
| New: implied–realised spread | 145,137 | 1.23% | 6.87% | -0.71 | -6.78% | 63.6% |
| New: VIX momentum 5d | 616,067 | 6.25% | 4.18% | -0.04 | -2.32% | 72.2% |
| New: VIX momentum 10d | 608,184 | 6.17% | 4.17% | -0.06 | -2.32% | 72.2% |
| New: VIX momentum 21d | 533,308 | 5.38% | 4.11% | -0.24 | -2.32% | 70.6% |
| New: downside risk | 612,692 | 6.12% | 6.03% | -0.03 | -5.61% | 72.7% |
| New: VIX–Nifty divergence | 770,833 | 7.89% | 4.30% | 0.32 | -2.32% | 75.0% |
| New: combined Ridge | 284,570 | 2.63% | 7.09% | -0.49 | -5.61% | 65.2% |

These are simulated-premium results. All rows retain the project’s modeled
cost assumptions, including the original notes that post-October-2024 charges
and some historical lot-size boundaries are unconfirmed.

## Statistical and robustness checks

The test is the paired mean of monthly net-return differences versus
always-sell, using Newey–West HAC standard errors. The accompanying stationary
block-bootstrap confidence intervals use paired differences; p-values are
Holm-adjusted over the eight new filters.

| New filter | HAC p-value | Holm p-value | Supported at 5%? |
|---|---:|---:|---|
| Direct VRP prediction | 1.000 | 1.000 | No; held-out trades matched always-sell |
| Implied–realised spread | 0.094 | 0.658 | No |
| VIX momentum 5d | 0.334 | 1.000 | No |
| VIX momentum 10d | 0.451 | 1.000 | No |
| VIX momentum 21d | 0.532 | 1.000 | No |
| Downside risk | 0.253 | 1.000 | No |
| VIX–Nifty divergence | 0.211 | 1.000 | No |
| Combined Ridge | 0.271 | 1.000 | No |

At matched 5% annualized volatility, the VIX–Nifty divergence filter has the
highest held-out Sharpe among the new filters (0.53 versus -0.79 for
always-sell), followed by 5-day and 10-day momentum (0.21 and 0.20). This
normalization is post hoc and does not establish achievable performance.
`regime_analysis.csv` contains the date- and VIX-regime breakdown; the small
number of held-out observations in some regimes precludes strong conclusions.

## Interpretation by experiment

- **Divergence** is the strongest candidate in this holdout and substantially
  reduced volatility and drawdown. It did not pass the statistical tests.
- **5d/10d momentum** improved held-out return and reduced risk measures versus
  always-sell; the 21d result was weaker. None was statistically significant.
- **Downside-risk** improved held-out return and Sharpe, but left maximum
  drawdown approximately unchanged.
- **Direct VRP prediction** selected every held-out cycle and was identical to
  always-sell; it did not add value in the final test.
- **Implied–realised spread** reduced return and Sharpe and only modestly
  reduced volatility; this variant was unsuccessful.
- **Combined Ridge** underperformed always-sell on return and Sharpe and did not
  materially reduce volatility; this combined feature set was unsuccessful.
- Original z-score-only and Ridge-only filters both had negative held-out
  Sharpe. The selected original combined filter also underperformed
  always-sell on return, Sharpe and drawdown.
- Original VIX scaling had the best nominal return and positive Sharpe, but
  carried extremely high volatility and a 31.61% held-out drawdown. The iron
  condor limited volatility and drawdown but produced almost no return and a
  negative Sharpe.

## Reference and caveats

Original Core 1 source, data and reports are retained in this project copy
without editing their contents. Full-period original figures are in the
inherited `reports/strategy_comparison.csv` and `RESULTS.md`; the original
selected-threshold held-out table is `reports/held_out_comparison.csv`.
`trades_filtered.csv` is the fixed-config full-period trade log, whereas the
published held-out benchmark uses development-selected thresholds; the
experiment records this distinction and reproduces the published held-out
aggregate from the always-sell trade log.

The held-out window is only 24 monthly cycles. The strategy is a short-vol
trade with material tail exposure; this research is not investment advice or
evidence of executable performance. Actual option quotes, bid/ask spreads,
fills, margin and verified current charges were not available in the cached
dataset.
