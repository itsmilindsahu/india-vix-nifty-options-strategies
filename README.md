# India VIX-Nifty Options Strategy Research

Reproducible research codebase testing monthly Nifty 50 short-volatility strategies driven
by India VIX across **three isolated data modes**:

- **`real_options_2015_2026`** — **12 years (143 monthly cycles, Jan 2015 – Nov 2026)** of
  official NSE legacy (pre-July 2024) and UDiFF (post-July 2024) F&O bhavcopy settlement
  prices (`reports/real_options_2015_2026/`).
- **`real_options` (24-cycle matched)** — Dec 2024 – Nov 2026 NSE settlement prices with
  frozen Update 1 thresholds, Holm tests, concentration diagnostics, Black-76 error,
  margin stress, and matched-notional checks (`reports/real_options_24_cycles/`).
- **`simulated_bs`** — Matched 24-cycle Black-Scholes premiums generated from the same
  historical index series and shared expiry calendar (`reports/simulated_bs/`).

> [!IMPORTANT]
> **Audit fixes reverse the preliminary Core 1 result.** After fixing contract lot sizes
> (`25`/`75`/`65`), monthly expiry identification (`24 April 2025`, excluding the weekly
> `30 April` contract), effective-dated STT (`0.15%` from `1 April 2026`), Ridge feature
> scaling, additive fixed-capital returns, and quote liquidity checks:
> - **12-year real NSE (`2015–2026`, 143 cycles):** `always_sell` loses **`-INR 345,371`**
>   (Option-P&L Sharpe `-0.15`, max DD `-13.25%`); `vix_scaled` loses **`-INR 2,054,019`**
>   (max DD `-79.70%`); Hansen's SPA vs cash `p = 0.880`, vs `always_sell` `p = 0.893`;
>   DSR = **`0.0033`**.
> - **24-cycle real NSE (`2024–2026`):** every Core 1 strategy loses money net of costs
>   (`always_sell`: **`-INR 97,868`**; `filtered`: **`-INR 251,070`**; `vix_scaled`:
>   **`-INR 547,871`**; `iron condor`: **`-INR 70,415`**), and **0 / 13** tested strategies
>   pass Holm correction at 5%.
>
> Full old-versus-new numbers are in [`RESULTS.md`](RESULTS.md) and
> [`docs/CHANGELOG_FIXES.md`](docs/CHANGELOG_FIXES.md). This project is research software,
> not investment advice.

> [!NOTE]
> Raw NSE bhavcopy ZIP archives are **not** bundled in this repository (gitignored under
> `data/raw/bhavcopy/`). Use `scripts/fetch_bhavcopy_history.py` to download official
> public archives from `nsearchives.nseindia.com`.

---

## Project Timeline & Milestones

| Milestone | What was added |
|---|---|
| Core 1 baseline | Monthly short ATM straddle, z-score & Ridge VRP filters, VIX-scaled straddle, iron condor, walk-forward engine |
| Update 1 filters | Direct VRP, implied-realised spread, 5/10/21d VIX momentum, downside risk, VIX-Nifty divergence, combined Ridge |
| P0 audit fixes | Expiry-specific lot sizes (`25`/`75`/`65`), shared non-overlapping `ExpiryCalendar` (`24 Apr 2025`), effective-dated STT (`0.15%` from `1 Apr 2026`), mode-isolated runner (`real_vs_model.py`) with SHA-256 manifest |
| P1 methodology | Additive fixed-capital returns + dual Sharpe definitions, `StandardScaler` + Ridge per fold, `t+1` execution & liquidity checks, wide NSE slippage sweep, paired HAC + Sharpe-diff block bootstrap CI + Holm across all 13 strategies, LOO/LTO concentration tables |
| P2 diagnostics | Forward-based Black-76 vs NSE error table, daily MTM margin-stress path (expiry-day intrinsic fix), fixed-rule matched-average-notional comparison |
| **12-year expansion** | Downloaded 355/356 official legacy + UDiFF bhavcopies (`2015–2024`, only `2021-03-30` returned `404`), combined with 64 cached archives (`419` total) to run `143` real NSE monthly cycles and all 10 Update 1 filters with real dev thresholds (`119` dev + `83` WF OOS + `24` held-out OOS) |

---

## Key Figures

### 12-Year Real NSE Equity & Drawdown (`2015–2026`, 143 Cycles)

![12-year real NSE equity curves](reports/real_options_2015_2026/equity_curves.png)

![12-year real NSE drawdowns](reports/real_options_2015_2026/drawdowns.png)

![12-year real NSE regime bars](reports/real_options_2015_2026/regime_bars.png)

### 24-Cycle Matched Comparison: Real NSE vs Black-Scholes

![Real NSE versus generated Black-Scholes P&L](reports/real_options_24_cycles/real_vs_black_scholes_pnl.png)

![24-cycle Update 1 strategy comparison](reports/real_options_24_cycles/update_1/strategy_comparison.png)

---

## Repository Structure

```text
config/                             Data, cost, and strategy YAML configs (with NSE circular citations)
data/
  raw/                              Nifty 50, India VIX, and gitignored bhavcopy/ archives
  processed/<mode>/                 Mode-isolated parquet caches (gitignored)
docs/
  ASSUMPTIONS.md                    Formulae, split, cost, and no-look-ahead rules
  AUDIT.md                          Code/data audit notes
  CHANGELOG_FIXES.md                Complete old-vs-new table across P0, P1, and P2 fixes
  PREREGISTRATION.md                Preregistered real-data timing hypotheses
scripts/
  fetch_bhavcopy_history.py         Resumable downloader for official NSE legacy & UDiFF ZIPs
reports/
  real_options_2015_2026/           12-year (143-cycle) real NSE backtest, regimes, WF, SPA/DSR
  real_options_24_cycles/           24-cycle NSE comparison, manifest.json, P2 diagnostics, update_1/
  simulated_bs/                     Matched 24-cycle Black-Scholes outputs & update_1/
src/vrp/                            Core package source (data, signals, pricing, strategies, stats, experiments)
tests/                              68 pytest unit & integration tests
app/                                Optional Streamlit dashboard
notebooks/                          Exploratory notebook
RESULTS.md                          Headline findings (12-year + 24-cycle + P2 diagnostics)
```

---

## Installation & Testing

Python 3.11+ is required (`68 passed` on the current commit).

```shell
python -m pip install -e ".[dev]"
python -m pytest tests -v
```

---

## Reproducing the Results

### 1. Download official NSE bhavcopy archives (2015–2024)

```shell
python scripts/fetch_bhavcopy_history.py --start-month 2015-01 --end-month 2024-11 --sleep 0.15
```

This fetches only the required monthly cycle boundary dates (`entry`, `entry+1`, `expiry`),
automatically choosing legacy (pre-`2024-07-08`) or UDiFF (`2024-07-08+`) archive URLs.

### 2. Rebuild the 24-cycle matched comparison (`real_options` vs `simulated_bs`)

```shell
python -m vrp.experiments.real_vs_model --bootstrap-reps 1000
```

Writes mode-isolated outputs to `reports/real_options_24_cycles/` (including
`manifest.json` with SHA-256 input/config/output hashes and Git commit) and
`reports/simulated_bs/`.

### 3. Rebuild the 12-year real NSE backtest (143 cycles, 2015–2026)

```shell
python -c "from pathlib import Path; from vrp.pipeline import run_full_pipeline; run_full_pipeline(Path('config'), Path('reports/real_options_2015_2026'), Path('data/processed/real_options_2015_2026'), data_mode_override='real_options', expiry_start_date='2015-01-01', fixed_window_report=False)"
```

### 4. Optional Streamlit dashboard

```shell
python -m streamlit run app/streamlit_app.py
```

---

## Output Locations

- `reports/real_options_2015_2026/` — `strategy_comparison.csv`, `regime_breakdown.csv`, `walkforward_folds.csv`, `summary.json` (SPA, DSR, bootstrap CIs), `slippage_sweep.csv`, PNG figures
- `reports/real_options_24_cycles/` — `comparison.csv`, `real_vs_black_scholes_comparison.csv`, `black76_vs_market_errors.csv`, `margin_stress_summary.csv`, `daily_mtm_path.csv`, `matched_notional_comparison.csv`, `slippage_sweep.csv`, `manifest.json`
- `reports/real_options_24_cycles/update_1/` — `heldout_comparison.csv`, `statistical_tests.csv` (paired HAC + Holm across 13 strategies + Sharpe-diff bootstrap CIs), `concentration_summary.csv`, `leave_one_out.csv`, `matched_volatility.csv`
- `reports/simulated_bs/` — matched 24-cycle Black-Scholes equivalents

---

## Main Caveats

- **Bhavcopy settlement prices are not guaranteed fills**; live bid-ask spreads and intraday
  liquidity are not captured.
- **One missing historical archive:** `2021-03-30` returned `404` on `nsearchives.nseindia.com`
  (logged transparently; never fabricated).
- **Black-76 forward proxy:** NIFTY futures rows were absent in the processed options parquet,
  so Black-76 used cost-of-carry `F = S * exp(r*T)`.
- **Margin is a proxy** (20% of underlying notional), not historical SPAN/exposure margin.
- **Cost & lot schedules:** verified against cited NSE circulars in `config/data.yaml` and
  `config/costs.yaml`, but users should re-check current SEBI/NSE/Budget notifications before
  any live application.
- **Short-volatility tail risk:** COVID-19 (`Feb–Jun 2020`, 5 cycles) lost `-INR 276,825` on
  `always_sell` (`5/5` tail-loss cycles), and `vix_scaled` hit `-79.70%` max drawdown.
