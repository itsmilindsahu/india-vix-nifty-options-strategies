# India VIX-Nifty Options Strategy Research

This repository is a reproducible research project for monthly Nifty 50
short-volatility strategies using India VIX. It contains:

- the original **Core 1** backtest,
- **Update 1** alternative entry filters,
- generated Black-Scholes premium results,
- real NSE UDiFF F&O bhavcopy premium results,
- walk-forward, held-out, robustness, and comparison reports.

> [!IMPORTANT]
> This project is research software, not investment advice or evidence of
> executable performance. NSE bhavcopy settlement prices are historical
> observations, not guaranteed fills. Costs, lot sizes, margin, liquidity,
> taxes, bid/ask spreads, and post-October-2024 charges remain modeled or
> partially unconfirmed.

> [!NOTE]
> NSE bhavcopy ZIP archives are not bundled in this repository. The real NSE
> result reports and comparison tables are included, but users who rerun the
> real-options pipeline must obtain the corresponding public bhavcopy archives
> and place them under `data/raw/bhavcopy/`.

## Development timeline

The project developed in a clear sequence:

```text
Initial project
      |
      v
Core 1 baseline
|  - monthly short-ATM straddle
|  - z-score and Ridge VRP filters
|  - VIX-scaled straddle
|  - iron condor
|  - walk-forward and held-out evaluation
|
v
Update 1 experiments
|  - direct VRP prediction
|  - implied-realised spread
|  - VIX momentum
|  - downside-risk filter
|  - VIX-Nifty divergence
|  - combined Ridge model
|
v
Visual and statistical validation
|  - held-out paired HAC tests
|  - bootstrap confidence intervals
|  - Holm adjustment
|  - animated lifecycle and decision explainers
|
v
Real NSE data comparison
   - NSE UDiFF F&O bhavcopy settlement prices
   - frozen Update 1 thresholds
   - actual entry and expiry dates
   - real NSE vs simulated comparison
```

### Repository milestones

| Update | What was added | Why it was added |
|---|---|---|
| Initial commit | Project structure, data pipeline, backtest engine, costs, strategies, and tests | Establish a reproducible VRP research baseline |
| Core 1 | Original straddle, filter, VIX-scaled, condor, walk-forward, held-out, and report outputs | Measure whether VRP and VIX signals improve a monthly short-volatility strategy |
| Update 1 | Eight additional entry-filter variants and robustness analysis | Test alternatives to the original z-score and Ridge filters |
| Visual Update | Four animated explainers and update-specific report figures | Make lifecycle, decisions, equity, and risk/return outputs easier to understand |
| Real NSE Update | NSE bhavcopy data, real-options reports, and real-versus-generated comparisons | Check whether conclusions change when option premiums come from actual NSE records |

## What is implemented

### Core 1

- Always-sell short ATM straddle
- VIX z-score filter
- Ridge VRP filter
- Selected z-score **OR** Ridge filter
- VIX-scaled straddle
- Iron condor

### Update 1

Update 1 keeps the baseline straddle, expiry schedule, capital convention, lot
sizing, and cost model unchanged. It changes only whether a monthly trade is
entered.

- Direct VRP prediction
- Implied minus realised variance spread
- 5-day, 10-day, and 21-day VIX momentum
- Downside-risk signal
- Asymmetric VIX-Nifty divergence
- Standardized combined Ridge model

Threshold candidates are selected only on development cycles. The 24-cycle
held-out window is not used to tune thresholds.

## Data and premium modes

| Mode | Spot and VIX | Option premium source |
|---|---|---|
| `real_options` | Historical Nifty 50 and India VIX | NSE UDiFF F&O bhavcopy settlement prices |
| `simulated_bs` | Historical Nifty 50 and India VIX | Black-Scholes-generated premiums |
| `synthetic` | Generated Heston spot and VIX path | Generated Black-Scholes premiums |

The real-options 24-cycle dataset is a same-period comparison:

- 24 monthly cycles: 2024-12 to 2026-11
- Actual NSE entry dates
- Actual NSE expiry dates
- Historical Nifty expiry closes for payoffs
- Published thresholds frozen from the simulated-premium development data

## Repository structure

```text
config/                       Data, cost, and strategy configuration
data/
  raw/                        Nifty, VIX, and NSE bhavcopy inputs
  processed/                  Cached processed data
  sample/                     Small labelled sample inputs
docs/                         Assumptions and audit documentation
reports/
  real_options_24_cycles/     Real NSE vs simulated comparisons
  update_1/                   Update 1 reports and animated GIFs
src/vrp/                      Source implementation
tests/                        Unit and integration tests
app/                          Optional Streamlit dashboard
notebooks/                    Exploratory notebook
README.md                     Project overview
RESULTS.md                    Research findings and figures
```

## Key figures

### Core 1 strategy comparison

![Core 1 strategy comparison](reports/strategy_comparison.png)

### Core 1 equity and drawdown history

![Core 1 equity curves](reports/equity_curves.png)

![Core 1 drawdowns](reports/drawdowns.png)

### Update 1 held-out comparison

![Update 1 strategy comparison](reports/update_1/strategy_comparison.png)

![Update 1 held-out equity and drawdowns](reports/update_1/heldout_equity_drawdowns.png)

### Update 1 strategy lifecycle

![Update 1 strategy lifecycle](reports/update_1/gifs/strategy_lifecycle.gif)

### Real NSE vs generated premium P&L

![Real NSE versus generated Black-Scholes P&L](reports/real_options_24_cycles/real_vs_black_scholes_pnl.png)

Full interpretation is in [RESULTS.md](RESULTS.md).

## Installation

Python 3.11 or newer is required.

```shell
python -m pip install -e ".[dev]"
python -m pytest tests -v
```

## Running the backtests

Run the original pipeline:

```shell
python -m vrp.pipeline
```

The pipeline uses `config/data.yaml`. It can use real NSE bhavcopy files,
generated Black-Scholes premiums, or synthetic data.

Run Update 1:

```shell
python -m vrp.experiments.new_filters --bootstrap-reps 1000
```

Run the optional dashboard:

```shell
python -m streamlit run app/streamlit_app.py
```

## Core output locations

- `reports/summary.json` - provenance and complete summary
- `reports/strategy_comparison.csv` - full-period Core 1 comparison
- `reports/held_out_comparison.csv` - final 24-cycle held-out comparison
- `reports/walkforward_folds.csv` - walk-forward fold results
- `reports/trades_*.csv` - per-cycle trade records
- `reports/update_1/` - Update 1 CSV, JSON, PNG, and GIF outputs
- `reports/real_options_24_cycles/` - NSE bhavcopy and real-versus-simulated
  comparison outputs

## Method

1. Align historical Nifty 50 and India VIX observations.
2. Construct monthly expiry cycles and entry dates.
3. Generate or load option premiums.
4. Use only information observable on or before entry.
5. Apply the strategy, position sizing, cost, and payoff rules.
6. Select thresholds from development data only.
7. Evaluate held-out performance and walk-forward robustness.
8. Compare real NSE settlement-premium results with generated-premium results.

The exact variance formula, data split, cost conventions, and no-look-ahead
rules are in [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md).

## Main caveats

- Black-Scholes premiums do not reproduce the NSE volatility surface.
- NSE settlement prices are not guaranteed executable fills.
- The real-options development sample is limited, so Update 1 thresholds cannot
  be retuned on real premium data.
- Post-October-2024 charges and historical lot-size boundaries require
  independent verification.
- Margin is modeled, not historical SPAN margin.
- The short-volatility strategies can experience substantial tail losses.
- A small held-out sample and regime sensitivity prevent strong conclusions.
