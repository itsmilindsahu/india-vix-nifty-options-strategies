# Research Results — India VIX & Nifty 50 Short-Volatility Strategies

> **Summary verdict:** After fixing contract lot sizes (`25`/`75`/`65`), monthly expiry
> selection (excluding the weekly 30 April 2025 contract), effective-dated STT (`0.15%`
> from 1 April 2026), Ridge feature scaling, fixed-capital return/Sharpe conventions, and
> liquidity checks, **every Core 1 strategy loses money net of costs on real NSE settlement
> prices** over both the **24-cycle matched holdout** and the **12-year (143-cycle) NSE
> history (2015–2026)**. No filter survives multiple-testing adjustment.

---

## 1. Full 12-Year Real NSE Results (`2015-01` – `2026-11`, 143 Cycles)

Source: official NSE legacy (pre-July 2024) and UDiFF (post-July 2024) F&O bhavcopy
settlement prices (`419` archives in `data/raw/bhavcopy/`, gitignored). Only `1` of `356`
requested historical dates (`2021-03-30`) returned `404` on NSE's archive.

| Strategy / Rule | Exec / Skip | Gross P&L (INR) | Net P&L (INR) | Costs (INR) | Ann. Ret (%) | Opt. Sharpe (no RF) | Exc. Sharpe (6.5% RF) | Max DD (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-sell straddle | 141 / 2 | -324,338 | **-345,371** | 21,033 | -0.58% | **-0.15** | -0.26 | -13.25% |
| Filtered straddle | 115 / 28 | -328,725 | **-345,694** | 16,969 | -0.58% | **-0.17** | -0.27 | -9.23% |
| VIX-scaled straddle | 141 / 2 | -1,966,107 | **-2,054,019** | 87,912 | -3.45% | **-0.14** | -0.24 | **-79.70%** |
| Iron condor (always-sell) | 78 / 65 | -229,762 | **-242,700** | 12,938 | -0.41% | **-0.31** | -0.41 | -5.50% |
| Walk-forward OOS (dev, 2018–2024) | 53 / 30 | -80,830 | **-88,616** | 7,785 | -0.26% | **-0.09** | -0.18 | -7.96% |
| Selected dev thresholds (2015–2024) | 107 / 12 | -18,268 | **-32,485** | 14,218 | -0.07% | **-0.02** | -0.14 | -9.55% |
| **Final held-out OOS (2024–2026)** | 18 / 6 | -305,981 | **-310,170** | 4,189 | -3.10% | **-0.53** | -0.64 | -6.94% |

### Regime Breakdown (`always_sell`, 143 Real NSE Cycles)

| Regime | Cycles | Exec | Net P&L (INR) | Ann. Ret (%) | Net Sharpe | Max DD (%) | Hit Rate | Tail Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Period (2015–2026) | 143 | 141 | **-345,371** | -0.58% | -0.15 | -13.25% | 53.1% | 7 |
| 1. Pre-2020 | 62 | 62 | +6,905 | +0.03% | +0.01 | -7.43% | 53.2% | 0 |
| **2. COVID-19 (Feb–Jun 2020)** | **5** | **5** | **-276,825** | **-13.29%** | **-1.30** | **-6.28%** | **20.0%** | **5** |
| 3. 2021–2024 Post-COVID | 50 | 48 | +47,552 | +0.23% | +0.08 | -6.13% | 54.0% | 0 |
| 4. Post-SEBI Reforms (Oct 2024+) | 26 | 26 | -123,004 | -1.14% | -0.18 | -5.65% | 57.7% | 0 |

### Formal Significance (`n = 143` Real NSE Cycles)

- **Hansen's SPA vs `always_sell`:** `p = 0.893` (cannot reject that `always_sell` is at least as good as all alternatives).
- **Hansen's SPA vs cash:** `p = 0.880` (cannot reject that cash is at least as good as all strategies).
- **Deflated Sharpe Ratio (DSR):** `0.0033`.
- **Always-sell 95% stationary block bootstrap Sharpe CI:** `[-0.573, +0.405]`.

### Update 1 Filters Trained on Real NSE Data (`119` Dev Cycles `2015–2024`, `83` WF OOS Cycles, `24` Held-Out OOS Cycles)

Full outputs: `reports/real_options_2015_2026/update_1/`. Thresholds were selected strictly on the
`119` real NSE development cycles (`2015-01` – `2024-11`) with **zero** holdout leakage.

| Filter | WF OOS (83m) P&L | WF OOS Opt. SR | WF OOS Exc. SR | Held-Out (24m) Exec | Held-Out (24m) P&L | Held-Out Opt. SR | Holm p | LOO rem. (top-1 dropped) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct VRP prediction | -84,835 | -0.09 | -0.16 | 5 / 24 | +54,726 | +0.69 | 1.000 | **-93,644** (`2026-11`) |
| Implied-realised spread | -458,211 | -0.44 | -0.48 | 0 / 24 | 0 | 0.00 | 1.000 | **-148,370** (`2026-11`) |
| VIX momentum 5d | +95,844 | +0.18 | +0.05 | 16 / 24 | -14,131 | -0.04 | 1.000 | **-162,501** (`2026-11`) |
| VIX momentum 10d | -25,282 | -0.06 | -0.17 | 11 / 24 | +122,304 | +0.42 | 1.000 | **-26,066** (`2026-11`) |
| VIX momentum 21d | +230,553 | +0.41 | +0.30 | 7 / 24 | +32,599 | +0.12 | 1.000 | **-115,771** (`2026-11`) |
| Downside-risk filter | -27,401 | -0.06 | -0.14 | 6 / 24 | +91,822 | +0.42 | 1.000 | **-56,548** (`2026-11`) |
| **VIX-Nifty divergence** | +18,908 | +0.03 | -0.09 | 8 / 24 | **-153,017** | **-0.61** | 1.000 | **-301,388** (`2026-11`) |
| Combined Ridge | -165,980 | -0.16 | -0.24 | 21 / 24 | -26,289 | -0.05 | 1.000 | **-144,884** (`2026-03`) |

- **0 / 13** tested strategies pass Holm-adjusted significance at 5% (`holm_adjusted_p_value = 1.000` for every single filter).
- **Every single filter's held-out excess over `always_sell` turns negative** when dropping just **one cycle** (`2026-11`, or `2026-03` for Combined Ridge).
- **VIX-Nifty divergence reverses completely** when calibrated on 119 real NSE dev cycles: it was `+INR 118,721` under BS-frozen thresholds, but loses **`-INR 153,017` (Sharpe `-0.61`)** on the real holdout.
- **VIX momentum 10d** (the 24-cycle BS-frozen leader) loses **`-INR 25,282` (Sharpe `-0.06`)** across the 83 real NSE walk-forward OOS cycles.

---

## 2. Matched 24-Cycle Comparison (`2024-12` – `2026-11`, Post-Fix)

### Core 1: Real NSE vs Matched Black-Scholes

| Strategy | Source | Exec / Skip | Net P&L (INR) | Opt. Sharpe (no RF) | Exc. Sharpe (6.5% RF) | Max DD (%) |
|---|---|---:|---:|---:|---:|---:|
| Always sell | Black-Scholes | 23 / 1 | +14,469 | +0.02 | -0.10 | -5.21% |
| Always sell | **NSE** | 24 / 0 | **-97,868** | -0.15 | -0.28 | -5.62% |
| Filtered | Black-Scholes | 21 / 3 | -149,263 | -0.24 | -0.35 | -6.60% |
| Filtered | **NSE** | 21 / 3 | **-251,070** | -0.40 | -0.51 | -6.94% |
| VIX scaled | Black-Scholes | 23 / 1 | -49,557 | -0.02 | -0.13 | -21.83% |
| VIX scaled | **NSE** | 24 / 0 | **-547,871** | -0.17 | -0.29 | -24.58% |
| Iron condor | Black-Scholes | 24 / 0 | -94,167 | -0.30 | -0.43 | -3.58% |
| Iron condor | **NSE** | 16 / 8 | **-70,415** | -0.33 | -0.46 | -3.17% |

### Update 1 Frozen Filters (24 Matched Cycles)

| Entry filter | BS P&L (INR) | NSE P&L (INR) | NSE Exec / Skip | NSE Opt. SR | Holm p (vs always_sell) |
|---|---:|---:|---:|---:|---:|
| Original z-score | -268,000 | -309,932 | 7 / 17 | -0.63 | 1.000 |
| Original Ridge | +150,047 | +97,228 | 10 / 14 | +0.32 | 1.000 |
| Direct VRP prediction | +14,469 | -97,868 | 24 / 0 | -0.15 | 1.000 |
| Implied-realised spread | -140,665 | -232,319 | 20 / 4 | -0.37 | 1.000 |
| VIX momentum 5d | +79,575 | -2,778 | 21 / 3 | -0.01 | 1.000 |
| VIX momentum 10d | +383,112 | **+284,516** | 20 / 4 | +0.68 | 1.000 |
| VIX momentum 21d | +310,590 | +225,342 | 19 / 5 | +0.55 | 1.000 |
| Downside-risk filter | +228,148 | +122,309 | 22 / 2 | +0.22 | 1.000 |
| VIX-Nifty divergence | +219,264 | +118,721 | 23 / 1 | +0.21 | 1.000 |
| Combined Ridge | 0 | 0 | 0 / 24 | 0.00 | 1.000 |

- **0 / 13** tested strategies are statistically significant after Holm correction at 5% (see `reports/real_options_24_cycles/update_1/statistical_tests.csv`).
- **Concentration (`concentration_summary.csv`):** `VIX-Nifty divergence` derives **100%** of its `+INR 216,589` excess over `always_sell` from skipping `2026-03` alone. Dropping `2026-03` and `2026-11` turns both `VIX momentum 10d` (`-INR 80,570`) and `21d` (`-INR 139,744`) negative.

---

## 3. P2 Diagnostics (24-Cycle Real NSE)

- **Black-76 vs NSE market ATM straddle (`black76_vs_market_errors.csv`):** Mean error **`+42.03 pts`**, MAE **`45.44 pts`** (cost-of-carry forward fallback because futures rows were absent in the processed options parquet).
- **Intra-cycle margin stress (`margin_stress_summary.csv`):** Worst intra-cycle MTM loss **`-INR 246,103`** (`2026-11-23`), peak margin proxy **`INR 785,273`** (`2025-12-01`, 15.7% of INR 5M capital).
- **Matched average notional (`matched_notional_comparison.csv`):** At `4.69x` scale (`INR 15.10M` avg notional), scaled `always_sell` (`-INR 459,192`, Sharpe `-0.15`) **beats** `VIX-scaled` (`-INR 547,871`, Sharpe `-0.17`).
- **Wide NSE slippage sweep (`slippage_sweep.csv`):** Already negative at `0` ticks (`-INR 97,232`), falling to `-INR 129,032` at `100` ticks and `-INR 142,542` at `200 bps` of premium per leg.

---

## 4. Result Map

- [Full changelog & old-vs-new audit](docs/CHANGELOG_FIXES.md)
- [12-year (2015–2026) strategy comparison](reports/real_options_2015_2026/strategy_comparison.csv)
- [12-year regime breakdown](reports/real_options_2015_2026/regime_breakdown.csv)
- [12-year walk-forward folds](reports/real_options_2015_2026/walkforward_folds.csv)
- [12-year summary JSON (SPA/DSR/Bootstrap)](reports/real_options_2015_2026/summary.json)
- [24-cycle NSE Core 1 comparison](reports/real_options_24_cycles/comparison.csv)
- [24-cycle real vs Black-Scholes comparison](reports/real_options_24_cycles/real_vs_black_scholes_comparison.csv)
- [24-cycle Update 1 statistical tests (Holm + Sharpe-diff CI)](reports/real_options_24_cycles/update_1/statistical_tests.csv)
- [24-cycle concentration diagnostics (LOO/LTO)](reports/real_options_24_cycles/update_1/concentration_summary.csv)
- [24-cycle Black-76 errors](reports/real_options_24_cycles/black76_vs_market_errors.csv)
- [24-cycle margin stress summary](reports/real_options_24_cycles/margin_stress_summary.csv)
- [24-cycle matched average notional comparison](reports/real_options_24_cycles/matched_notional_comparison.csv)
- [24-cycle manifest (SHA-256 + Git commit)](reports/real_options_24_cycles/manifest.json)
