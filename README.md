# India VIX–Nifty Options Strategy Research

Research code for **Core 1**, a monthly Nifty 50 short-volatility strategy,
and **Update 1**, an extension testing alternative India VIX entry filters.
The project is for reproducible research—not investment advice or evidence of
executable trading performance.

> **Important data caveat:** the available run uses historical Nifty and India
> VIX observations, but its option premiums are generated with Black–Scholes.
> They are **simulated premiums, not historical NSE option prices**. Actual
> quotes, fills, liquidity, margin, and post-October-2024 charges are not
> established by these results.

## Latest results: Update 1 held-out test

The table reports the last 24 complete monthly cycles (2024-12–2026-11), with
development-only threshold selection and the original fixed INR 5,000,000
capital convention. Sharpe is annualized against the project’s 6.5% annual
risk-free assumption. Win rate is over executed cycles.

| Strategy / entry filter | Net P&L (INR) | Annualized return | Annualized volatility | Sharpe | Max drawdown | Win rate |
|---|---:|---:|---:|---:|---:|---:|
| Core 1 always-sell short straddle | 339,088 | 3.19% | 7.11% | -0.41 | -5.61% | 66.7% |
| Core 1 selected z-score OR Ridge filter | 176,966 | 1.56% | 6.66% | -0.68 | -8.27% | 65.0% |
| Core 1 VIX-scaled straddle | 1,540,965 | 8.35% | 36.94% | 0.25 | -31.61% | 66.7% |
| Core 1 iron condor | 8,664 | 0.03% | 3.56% | -1.75 | -4.09% | 79.2% |
| Original z-score only (z > 0.5) | -143,685 | -1.59% | 5.73% | -1.35 | -7.07% | 62.5% |
| Original Ridge VRP only (prediction > 0.002) | 277,732 | 2.78% | 2.49% | -1.42 | -1.13% | 66.7% |
| Update 1 direct VRP prediction | 339,088 | 3.19% | 7.11% | -0.41 | -5.61% | 66.7% |
| Update 1 implied–realised spread | 145,137 | 1.23% | 6.87% | -0.71 | -6.78% | 63.6% |
| Update 1 VIX momentum 5d | 616,067 | 6.25% | 4.18% | -0.04 | -2.32% | 72.2% |
| Update 1 VIX momentum 10d | 608,184 | 6.17% | 4.17% | -0.06 | -2.32% | 72.2% |
| Update 1 VIX momentum 21d | 533,308 | 5.38% | 4.11% | -0.24 | -2.32% | 70.6% |
| Update 1 downside-risk filter | 612,692 | 6.12% | 6.03% | -0.03 | -5.61% | 72.7% |
| Update 1 VIX–Nifty divergence | 770,833 | 7.89% | 4.30% | 0.32 | -2.32% | 75.0% |
| Update 1 combined Ridge | 284,570 | 2.63% | 7.09% | -0.49 | -5.61% | 65.2% |

The VIX–Nifty divergence filter led the new filters on this holdout; 5d/10d
momentum and downside-risk filters also lowered measured risk versus
always-sell. **None of the eight new filters’ improvements was statistically
supported** by paired Newey–West tests after Holm multiple-testing correction.
The direct VRP filter made the same decisions as always-sell over this
particular holdout. The VIX-scaled strategy had the largest nominal return but
also exceptionally high volatility and drawdown. These are exploratory
results from only 24 cycles, not evidence of a robust advantage.

## Animated visual walkthrough

These GIFs animate the **historical held-out backtest** to explain the process;
they are not live market feeds, streaming signals, or trading instructions.
They are regenerated automatically when the Update 1 experiment is run.

### Strategy lifecycle

Market observations feed causal signals, a development-selected filter gates
entry, and the original monthly position is held to expiry before modeled costs
and net P&L are shown.

![Animated strategy lifecycle](reports/update_1/gifs/strategy_lifecycle.gif)

### Held-out equity and drawdown

The lines reveal each monthly cycle for always-sell, VIX scaling, 5-day VIX
momentum, VIX–Nifty divergence, and combined Ridge. VIX scaling has the largest
nominal return, but also far greater volatility and drawdown.

![Animated held-out equity and drawdown](reports/update_1/gifs/heldout_equity.gif)

### Divergence filter decisions

Each dot is the divergence score available at entry. Green means the
development-selected cutoff passed; grey means the filter skipped the trade.
Bars show the corresponding net expiry P&L, which is an outcome—not a signal
known at entry.

![Animated VIX–Nifty divergence decisions](reports/update_1/gifs/divergence_filter_decisions.gif)

### Risk and return

Strategies appear one at a time. The x-axis is annualized volatility, the
y-axis is annualized net return, color is Sharpe, and larger markers represent
larger maximum drawdowns. The dashed line marks 5% volatility.

![Animated held-out risk-return comparison](reports/update_1/gifs/heldout_risk_return.gif)

For per-filter statistics, fold results, confidence intervals, regimes,
matched-volatility analysis, and caveats, see
[`reports/update_1/RESEARCH_REPORT.md`](reports/update_1/RESEARCH_REPORT.md)
and the machine-readable files in [`reports/update_1/`](reports/update_1/).
Original Core 1 report outputs are retained separately in [`reports/`](reports/).

## What is backtested

### Strategies

- **Always-sell straddle:** sell the nearest-at-the-money Nifty call and put
  for each monthly cycle.
- **VIX z-score filter:** enter only when India VIX’s trailing z-score clears
  the configured threshold.
- **Ridge VRP filter:** enter only when the walk-forward forecast of future
  30-calendar-day variance risk premium clears its threshold.
- **Combined original filter:** apply the configured z-score OR Ridge rule;
  the published held-out comparison uses thresholds selected on development
  cycles.
- **VIX-scaled straddle:** vary lot count with VIX, bounded by configured scale
  limits; this changes exposure and is a reference strategy, not an entry-only
  filter.
- **Iron condor:** sell defined-risk call and put spreads around the index.
- **Update 1 filters:** direct VRP prediction; implied-minus-realised variance
  spread; 5-, 10-, and 21-day VIX momentum; Nifty downside-risk signals;
  asymmetric VIX–Nifty regression divergence; and a standardized, regularized
  combined Ridge predictor. Each is tested independently without changing the
  baseline straddle or its sizing.

### Trade lifecycle

1. Align daily Nifty and India VIX closes.
2. Derive monthly expiry cycles and enter on the configured trading date near
   30 calendar days before expiry.
3. Use only signals observable on or before entry. Execute the configured
   short straddle (or comparison strategy), apply the existing lot schedule,
   costs and slippage assumptions, and hold to expiry settlement.
4. Attribute net P&L to the original fixed capital of INR 5,000,000; skipped
   filter cycles contribute zero return.

## Update 1 methodology

- **VRP target:** India VIX implied variance is `(VIX / 100)^2`. The
  forward-realised-variance outcome uses Nifty log returns over the next 30
  calendar days and is an ex-post label, not a contemporaneous signal.
- **Direct prediction:** Ridge forecasts forward VRP from trailing market
  features. A training label is eligible only after its full 30-calendar-day
  horizon matures.
- **Spread:** compare annualized India VIX implied variance with trailing
  21-trading-day realised variance.
- **VIX momentum:** negate VIX percentage changes over 5, 10, or 21 trading
  days, so falling VIX is evaluated as a more favourable
  selling condition.
- **Downside risk:** combine trailing downside realised variance and recent
  negative Nifty returns; normalize against trailing history.
- **Divergence:** model VIX log returns from Nifty log returns using separate
  slopes for negative and non-negative index moves. Fit the regression on
  trailing observations only; score each date’s residual against lagged
  trailing residual dispersion.
- **Combined model:** standardize the signal set and use Ridge (alpha 10) to
  forecast matured VRP labels. This regularizes correlated predictors.
- **Threshold selection:** test a fixed set of development-sample signal
  quantiles and select by net Sharpe on development data only. The final
  held-out data does not select thresholds.
- **Walk-forward:** expanding training windows (minimum 36 monthly cycles),
  12-cycle test steps, and an expiry-before-test-entry embargo. The final
  24-cycle held-out period follows the original project split; one boundary
  cycle is excluded from development.
- **Inference:** monthly metrics include net return, volatility, Sharpe,
  maximum drawdown, executed-trade win rate and profit factor. Paired held-out
  excess returns are assessed with Newey–West HAC tests, stationary
  block-bootstrap confidence intervals, and Holm adjustment across the new
  filters. Results are also split by date and VIX regimes.
- **Matched volatility:** a separate post-hoc normalization compares held-out
  returns at 5% annualized volatility. It is not a resimulation of lots,
  margin, costs, or executable performance.

Full details and definitions are in
[`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md) and
[`reports/update_1/experiment_metadata.json`](reports/update_1/experiment_metadata.json).

## Quick start

Python 3.11 or newer is required. From the repository root:

```shell
python -m pip install -e ".[dev]"
python -m vrp.experiments.new_filters --bootstrap-reps 1000
python -m pytest tests -v
```

The experiment runs from included processed inputs and Core 1 trade logs; no
market-data download is required. Outputs are written to `reports/update_1/`.
This includes four animated GIFs in `reports/update_1/gifs/`.
Use `--root <project-directory>` to select a project copy and
`--bootstrap-reps <count>` to set bootstrap repetitions (minimum 100).

To regenerate the original Core 1 pipeline outputs instead:

```shell
python -m vrp.pipeline
```

**Note:** the original pipeline writes to `reports/` and can replace inherited
Core 1 outputs. Update 1 runs do not overwrite those original reports.

The install includes the project in editable mode, so no `PYTHONPATH` setting
is needed. The pipeline attempts to download daily `^INDIAVIX` and `^NSEI`
history. On download failure it reports the error and tries manual files in
`data/raw/`, the bundled sample in `data/sample/`, then labelled synthetic
inputs. Configure the requested `data_mode` in `config/data.yaml`.

Run tests with `python -m pytest tests -v`. To start the optional dashboard,
run `python -m streamlit run app/streamlit_app.py`.

## Data modes

Every report table, figure title, and `reports/summary.json` identifies the mode
that produced it.

- `real_options`: real VIX and Nifty inputs plus NSE bhavcopy option prices.
  Supply strike-level NSE bhavcopy files under `data/raw/bhavcopy/`.
- `simulated_bs` (default): real VIX and Nifty inputs, with option premiums
  computed using Black-Scholes and India VIX as implied volatility. Every
  output states **SIMULATED PREMIUMS - not NSE prices**.
- `synthetic`: simulated VIX, Nifty, and option data. Outputs state **SYNTHETIC**.

`real_options` refers to historical quoted/settlement prices, not guaranteed
fills. Execution, slippage, and margin remain modeled.

## Outputs

`python -m vrp.pipeline` writes to `reports/`:

- `summary.json` — mode and data provenance, row/date ranges, final held-out
  metrics, selected thresholds, and statistical summaries.
- `strategy_comparison.csv` and `.tex` — gross and net trade counts, win rates,
  annualized returns, volatility, Sharpe, and maximum drawdown.
- `held_out_comparison.csv` and `.tex` — the same metrics for the final held-out
  period, including the always-sell, filtered, VIX-scaled, condor, and cash
  benchmarks.
- `regime_breakdown.csv` and `.tex`, `walkforward_folds.csv` and `.tex`,
  `slippage_sweep.csv` and `.tex`.
- `trades_*.csv` — per-cycle trade and skip records.
- `equity_curves.png`, `drawdowns.png`, `vrp_distribution.png`,
  `regime_bars.png`, `strategy_comparison.png`, `vix_regimes.png`, `variance_comparison.png`,
  `vrp_timeseries.png`, `gross_net_cumulative_returns.png`, and
  `walkforward_sharpe.png`. Figures are saved at 200 dpi and include the mode
  in the title.
- Processed market inputs are cached under `data/processed/`.

## Method and limitations

The signal features use data available on or before their decision date. The
forward realized-variance label is ex-post and is only eligible for training
after its outcome horizon has elapsed; it is not itself a tradable signal. The
latest 24 complete monthly cycles are held out by default on sufficiently long
histories. For shorter data, the pipeline reduces the holdout and training
windows and reports their actual sizes; it fails clearly if too few cycles
remain for a clean split. Thresholds are selected only from development cycles.
The exact variance formula, return denominator, and split rules are documented in
[`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md).

Key limitations:

- In `simulated_bs`, Black-Scholes premiums do not reproduce the NSE volatility
  surface, market liquidity, bid/ask spreads, or actual fills.
- The cost schedule after October 2024 and the configured historical lot-size
  boundaries are unconfirmed; see comments in `config/costs.yaml` and
  `config/data.yaml`. Do not treat affected net results as definitive.
- Margin is a configurable proxy, not historical SPAN margin. Order fills,
  market impact, exercise/settlement, taxes, and broker-specific charges can
  differ from the model.
- The sample is finite and strategy returns are sensitive to data quality,
  costs, expiry selection, and market regime. Walk-forward and held-out results
  can be noisy and are not guarantees of future performance.
- The simulated option-chain generator is not a substitute for complete
  strike-level historical options data.

## How to turn simulated_bs into a real options backtest

1. Obtain complete, date-stamped NSE Nifty option bhavcopy data with strike,
   option type, expiry, settlement/close price, and contract quantity for every
   entry and expiry date.
2. Verify the actual monthly expiry cycles and holiday adjustments in those
   files; do not infer missing contract quotes.
3. Confirm the effective lot-size schedule from official NSE circulars and
   contract specifications.
4. Add historical SPAN/exposure margin requirements if reporting capital or
   margin efficiency.
5. Specify and validate fill assumptions, including bid/ask side, slippage,
   partial fills, liquidity, and order timing.
6. Verify effective-dated brokerage, STT, exchange charges, SEBI fees, stamp
   duty, and GST against official notices before interpreting net returns.

## What would invalidate these results

Discard or materially discount results if any of the following are true:

1. VIX and Nifty dates are misaligned, contain bad prices, or use inconsistent
   calendars.
2. Entry or exit mapping uses information not available at the decision time,
   or forward labels enter training before they mature.
3. Historical contract expiry dates, lot sizes, or bhavcopy prices are wrong or
   incomplete.
4. Simulated premiums are mistaken for observed NSE prices, or the real option
   surface differs materially from the Black-Scholes assumptions.
5. The cost schedule is stale or incorrect. Rates after October 2024 are not
   confirmed in this repository; a change can materially alter net results.
6. Modeled slippage, fills, margin, or exercise/settlement differ materially
   from realizable trading.
7. Thresholds or strategy choices were selected using the final held-out
   period, or the observed advantage disappears out of sample.
8. The conclusion depends on a few extreme observations, regimes, or parameter
   choices and is not robust to plausible alternatives.

## Update 1: alternative entry filters

This project copy adds the Core 1 filter experiment in `src/vrp/experiments/`.
The original Core 1 reports at `reports/` and the input datasets are retained
as references; Update 1 outputs are written separately to `reports/update_1/`.
The source project outside this folder is not modified.

From this directory, install the declared dependencies and run:

```shell
python -m pip install -e ".[dev]"
python -m vrp.experiments.new_filters --bootstrap-reps 1000
python -m pytest tests -v
```

The experiment uses the included processed inputs and historical Core 1 trade
logs, so it does not need to download market data. Optional flags are
`--root <project-directory>` and `--bootstrap-reps <count>` (minimum 100).
`reports/update_1/README.md` summarizes the outputs, comparison methodology,
and results. Read `reports/update_1/RESEARCH_REPORT.md` for conclusions.

Thresholds are selected on development cycles only. Walk-forward folds use an
expanding training period and exclude training cycles whose expiry is not
before the first test entry. The final held-out window follows the original
24-cycle split, with the intervening cycle excluded from development to match
the original project split. The combined predictor uses StandardScaler and
Ridge (alpha 10) and only trains on 30-day VRP labels that have matured.

All comparisons retain the project’s fixed INR 5,000,000 capital, monthly
expiry schedule, lot sizing, and cost model. New entry filters change whether a
baseline short straddle is taken, not the underlying strategy. Option premiums
remain Black-Scholes simulations and are not actual historical NSE option
prices. The original Core 1 full-period `trades_filtered.csv` uses its fixed
configured thresholds; the reported held-out filtered benchmark uses
development-selected thresholds from the original `summary.json`. These are
reported separately because their trade logs are not interchangeable.
