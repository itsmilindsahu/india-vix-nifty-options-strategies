# Research Results and Update Timeline

This document summarizes what was built, how the reasoning evolved, and which
results were produced in the Core 1, Update 1, and real NSE phases.

> [!NOTE]
> All P&L values use the project's fixed INR 5,000,000 capital convention
> unless a table says otherwise. The main result period is 24 monthly cycles
> from 2024-12 through 2026-11.

## Project timeline

### Phase 1: Core 1 baseline

The first stage built a complete research pipeline:

- historical Nifty 50 and India VIX alignment,
- monthly entry and expiry cycle construction,
- short-ATM straddle, VIX-scaled straddle, and iron condor implementations,
- z-score and Ridge VRP filters,
- fixed-cost, lot-size, margin, and slippage assumptions,
- development/held-out splitting and walk-forward evaluation.

The first figure below summarizes the Core 1 strategy universe.

![Core 1 strategy comparison](reports/strategy_comparison.png)

### Phase 2: Update 1 filter expansion

The original z-score and Ridge filters were insufficiently flexible, so
Update 1 tested eight independent entry-filter variants. The project retained
the existing short straddle rather than redesigning the underlying trade.

New filters:

1. direct VRP prediction,
2. implied minus realised variance spread,
3. 5-day VIX momentum,
4. 10-day VIX momentum,
5. 21-day VIX momentum,
6. downside-risk signal,
7. VIX-Nifty divergence,
8. standardized combined Ridge model.

Thresholds were selected only on development data. The held-out 24-cycle
window was not used for threshold tuning.

![Update 1 strategy comparison](reports/update_1/strategy_comparison.png)

### Phase 3: Historical validation and explainability

Update 1 added:

- expanding-window walk-forward analysis,
- paired Newey-West HAC tests,
- stationary block-bootstrap intervals,
- Holm adjustment across the eight new filters,
- regime analysis,
- post-hoc 5% volatility normalization,
- animated lifecycle and decision explainers.

![Update 1 held-out equity and drawdowns](reports/update_1/heldout_equity_drawdowns.png)

![Matched-volatility comparison](reports/update_1/matched_volatility_comparison.png)

### Phase 4: Real NSE option comparison

The final stage added NSE UDiFF F&O bhavcopy settlement prices. This was done
because Black-Scholes premiums are not observed NSE option prices.

The real comparison used:

- the same 24 monthly cycle IDs,
- NSE entry dates,
- NSE expiry dates,
- NSE bhavcopy settlement prices,
- historical Nifty closes for expiry payoffs,
- frozen thresholds from the generated-premium runs.

No threshold was tuned on the real-premium holdout.

![Real NSE versus generated Black-Scholes P&L](reports/real_options_24_cycles/real_vs_black_scholes_pnl.png)

## Core 1 generated-premium results

### Full-period comparison

| Strategy | Executed / skipped | Net P&L (INR) | Net annualized return | Net volatility | Net Sharpe | Net max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| Always-sell straddle | 225 / 0 | 673,104 | 0.65% | 3.71% | -1.51 | -9.66% |
| Filtered straddle | 156 / 69 | 168,292 | 0.12% | 3.33% | -1.84 | -9.66% |
| VIX-scaled straddle | 225 / 0 | 5,023,446 | 2.70% | 21.77% | -0.04 | -52.58% |
| Iron condor | 225 / 0 | 444,490 | 0.46% | 1.50% | -3.89 | -4.09% |

### Final 24-cycle held-out comparison

| Strategy | Executed / skipped | Net P&L (INR) | Net annualized return | Net volatility | Net Sharpe | Net max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| Always-sell straddle | 24 / 0 | 339,088 | 3.19% | 7.11% | -0.41 | -5.61% |
| Selected z-score OR Ridge filter | 20 / 4 | 176,966 | 1.56% | 6.66% | -0.68 | -8.27% |
| VIX-scaled straddle | 24 / 0 | 1,540,965 | 8.35% | 36.94% | 0.25 | -31.61% |
| Iron condor | 24 / 0 | 8,664 | 0.03% | 3.56% | -1.75 | -4.09% |
| Cash benchmark | — | 0 | 0.00% | 0.00% | 0.00 | 0.00% |

### Core 1 interpretation

- Always-sell had positive net P&L but negative Sharpe on the holdout.
- The filtered straddle underperformed always-sell.
- VIX scaling had the strongest nominal return and positive Sharpe, but carried
  extreme volatility and drawdown.
- The iron condor controlled risk but produced almost no net return.

![Core 1 equity curves](reports/equity_curves.png)

![Core 1 drawdowns](reports/drawdowns.png)

## Update 1 generated-premium results

| Filter | Net P&L (INR) | Annualized return | Annualized volatility | Sharpe | Max drawdown | Win rate |
|---|---:|---:|---:|---:|---:|---:|
| Always-sell reference | 339,088 | 3.19% | 7.11% | -0.41 | -5.61% | 66.7% |
| Direct VRP prediction | 339,088 | 3.19% | 7.11% | -0.41 | -5.61% | 66.7% |
| Implied-realised spread | 145,137 | 1.23% | 6.87% | -0.71 | -6.78% | 63.6% |
| VIX momentum 5d | 616,067 | 6.25% | 4.18% | -0.04 | -2.32% | 72.2% |
| VIX momentum 10d | 608,184 | 6.17% | 4.17% | -0.06 | -2.32% | 72.2% |
| VIX momentum 21d | 533,308 | 5.38% | 4.11% | -0.24 | -2.32% | 70.6% |
| Downside-risk | 612,692 | 6.12% | 6.03% | -0.03 | -5.61% | 72.7% |
| VIX-Nifty divergence | 770,833 | 7.89% | 4.30% | 0.32 | -2.32% | 75.0% |
| Combined Ridge | 284,570 | 2.63% | 7.09% | -0.49 | -5.61% | 65.2% |

The VIX-Nifty divergence filter led the generated-premium holdout. Momentum
and downside-risk also reduced measured risk, but none of the eight Update 1
improvements was statistically supported after Holm adjustment.

### Update 1 animated walkthrough

![Update 1 strategy lifecycle](reports/update_1/gifs/strategy_lifecycle.gif)

![Update 1 divergence filter decisions](reports/update_1/gifs/divergence_filter_decisions.gif)

![Update 1 held-out equity and drawdown](reports/update_1/gifs/heldout_equity.gif)

![Update 1 held-out risk-return comparison](reports/update_1/gifs/heldout_risk_return.gif)

## Real NSE 24-cycle results

| Strategy | Generated Black-Scholes P&L (INR) | Real NSE P&L (INR) | Real minus generated (INR) |
|---|---:|---:|---:|
| Always-sell straddle | 339,088 | 105,029 | -234,059 |
| Filtered straddle | 176,966 | -45,857 | -222,823 |
| VIX-scaled straddle | 1,540,965 | 417,371 | -1,123,593 |
| Iron condor | 8,664 | -86,379 | -95,044 |

The real NSE comparison reversed or weakened the positive simulated result for
the filtered straddle and showed materially lower P&L for every Core 1
comparison.

## Update 1 real NSE filter results

| Entry filter | Generated P&L (INR) | Real NSE P&L (INR) | NSE executed / skipped |
|---|---:|---:|---:|
| Original z-score | -143,685 | -207,078 | 8 / 16 |
| Original Ridge | 277,732 | 235,583 | 6 / 18 |
| Direct VRP | 339,088 | 105,029 | 24 / 0 |
| Implied-realised spread | 145,137 | -72,121 | 22 / 2 |
| VIX momentum 5d | 616,067 | 421,897 | 18 / 6 |
| VIX momentum 10d | 608,184 | 397,453 | 18 / 6 |
| VIX momentum 21d | 533,308 | 337,078 | 17 / 7 |
| Downside-risk | 612,692 | 395,824 | 22 / 2 |
| VIX-Nifty divergence | 770,833 | 559,785 | 20 / 4 |
| Combined Ridge | 284,570 | 56,586 | 23 / 1 |

The VIX-Nifty divergence filter was highest among the real NSE Update 1
filters. It remained below the 24-cycle generated-premium P&L and had negative
real Sharpe (-0.16).

## Conclusions

1. Historical Nifty and India VIX data are real.
2. The original and Update 1 generated-premium results use simulated option
   prices.
3. The repository also contains real NSE bhavcopy settlement-price results.
4. Real NSE P&L was below generated Black-Scholes P&L for every Update 1 filter.
5. The strongest generated-premium candidate did not become statistically
   significant.
6. The real NSE run is too short and incomplete for a real-premium development
   sample to support durable strategy claims.
7. Bhavcopy settlement prices are not guaranteed fills, and modeled costs and
   lot sizes remain uncertain.

## Complete result map

- [Core 1 summary](reports/summary.json)
- [Core 1 held-out table](reports/held_out_comparison.csv)
- [Core 1 trade records](reports/trades_always_sell.csv)
- [Update 1 report](reports/update_1/RESEARCH_REPORT.md)
- [Update 1 metadata](reports/update_1/experiment_metadata.json)
- [Real NSE Core 1 comparison](reports/real_options_24_cycles/comparison.csv)
- [Real NSE per-cycle trades](reports/real_options_24_cycles/trades.csv)
- [Real NSE Update 1 comparison](reports/real_options_24_cycles/update1_filters_comparison.csv)
- [Real NSE Update 1 trades](reports/real_options_24_cycles/update1_filters_trades.csv)
- [Real vs generated summary](reports/real_options_24_cycles/real_vs_synthetic_summary.json)
