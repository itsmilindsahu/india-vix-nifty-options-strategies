# Fix and rerun changelog

All regenerated figures below come from the staging checkout running
`python -m vrp.experiments.real_vs_model --bootstrap-reps 1000` (with frozen
Core 1 and Update 1 development thresholds) and the `p2_diagnostics` expiry-day
intrinsic-value fix.

## Headline old-versus-new table (24-cycle NSE real options)

| Strategy | Old report net P&L (INR) | Lot-only estimate (INR) | Regenerated net P&L (INR) | Option-P&L Sharpe (no RF) | Collateral-excess Sharpe | Max DD (%) | Executed / Skipped | Cause of movement |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Core 1: Always-sell straddle | 105,029 | ~65,900 | **-97,868** | -0.15 | -0.28 | -5.62% | 24 / 0 | P0.1 lots (25/75/65), P0.2 Apr 24 expiry + non-overlap, P0.3 Apr 2026 STT, P1.3 t+1 & liquidity |
| Core 1: Frozen filtered straddle | -45,857 | ~-21,200 | **-251,070** | -0.40 | -0.51 | -6.94% | 21 / 3 | Same P0/P1 fixes; P1.2 scaled Ridge |
| Core 1: VIX-scaled straddle | 417,371 | ~247,700 | **-547,871** | -0.17 | -0.29 | -24.58% | 24 / 0 | Same P0/P1 fixes; larger lot exposure amplifies losses |
| Core 1: Iron condor | -86,379 | ~-98,100 | **-70,415** | -0.33 | -0.46 | -3.17% | 16 / 8 | Same P0/P1 fixes + P1.3 liquidity rejections |
| Update 1: Direct VRP prediction | 105,029 | — | **-97,868** | -0.15 | -0.28 | -5.62% | 24 / 0 | Same as always-sell (still trades all 24 cycles) |
| Update 1: Implied-realised spread | -72,121 | — | **-232,319** | -0.37 | -0.47 | -6.20% | 20 / 4 | P0.1–P0.3, P1.3 |
| Update 1: VIX momentum 5d | 421,897 | — | **-2,778** | -0.01 | -0.13 | -6.62% | 21 / 3 | P0.1–P0.3, P1.3 |
| Update 1: VIX momentum 10d | 397,453 | — | **284,516** | 0.68 | 0.52 | -3.35% | 20 / 4 | P0.1–P0.3, P1.3 (Holm p = 1.00) |
| Update 1: VIX momentum 21d | 337,078 | — | **225,342** | 0.55 | 0.39 | -3.53% | 19 / 5 | P0.1–P0.3, P1.3 (Holm p = 1.00) |
| Update 1: Downside-risk filter | 395,824 | — | **122,309** | 0.22 | 0.08 | -5.39% | 22 / 2 | P0.1–P0.3, P1.3 (Holm p = 1.00) |
| Update 1: VIX-Nifty divergence | 559,785 | ~447,800 | **118,721** | 0.21 | 0.07 | -5.39% | 23 / 1 | P0.1–P0.3, P1.3; now skips only 2026-03 (Holm p = 1.00) |
| Update 1: Combined Ridge | 56,586 | — | **0** | 0.00 | 0.00 | 0.00% | 0 / 24 | P1.2 scaled Ridge skips all 24 cycles at frozen threshold |
| Reference: VIX z-score only | -207,078 | — | **-309,932** | -0.63 | -0.68 | -6.91% | 7 / 17 | P0.1–P0.3, P1.3 |
| Reference: Ridge VRP only | 235,583 | — | **97,228** | 0.32 | 0.20 | -2.72% | 10 / 14 | P0.1–P0.3, P1.2, P1.3 |

**Key conclusion reversal:** Every Core 1 strategy is now **negative net of costs** on the
24-cycle NSE sample, including `always_sell` (from +INR 105,029 to -INR 97,868) and
`vix_scaled` (from +INR 417,371 to -INR 547,871). None of the 13 tested strategies achieves
statistical significance after Holm adjustment (`holm_adjusted_p_value` is 0.64 for Core 1
filtered and 1.00 for all other strategies).

## Matched real NSE vs Black-Scholes comparison

| Strategy | Matched cycles | Real executed | BS executed | Real NSE net P&L (INR) | BS net P&L (INR) | Real minus BS (INR) |
|---|---:|---:|---:|---:|---:|---:|
| Always sell | 24 | 24 | 23 | -97,868 | 14,469 | -112,337 |
| Frozen filtered | 24 | 21 | 20 | -251,070 | -149,263 | -101,806 |
| VIX scaled | 24 | 24 | 23 | -547,871 | -49,557 | -498,314 |

## P0.1: expiry-specific lot sizes

The original 24-cycle NSE report applied lot size 75 to every cycle.
- `2024-12` (expiry `2024-12-26`) and `2025-01` (expiry `2025-01-30`) now use lot size **25**.
- `2025-02` through `2025-12` use lot size **75**.
- `2026-01` onward (11 cycles) use lot size **65**.
- `get_lot_size` now raises on unmatched dates.

Worked example (`2024-12-31` to `2025-01-30`, always-sell, 2 lots):
- Lot size: **25** (total qty 50, not 150)
- Entry premium: **INR 39,002.50** (old reported: INR 117,008)
- Exit cash: **INR 20,025.00**
- Costs: **INR 112.36**
- Net profit: **INR 18,865.14** (old reported: INR 56,690)

## P0.2: scheduled monthly expiry identification

`ExpiryCalendar` selects the scheduled monthly expiry weekday, rolls holidays back using
observed trading sessions, and cross-checks NIFTY futures expiries when present. For April
2025 this selects **2025-04-24** (entry `2025-03-28`); `2025-04-30` remains a weekly expiry.
Non-overlap is asserted.

## P0.3: effective-dated STT

From `2026-04-01`, STT is **0.15%** on option sale premium and **0.15%** on exercise.
Entry charges use the entry-date schedule; exercise STT uses the expiry-date schedule.
Unmatched dates raise.

## P0.4: mode-isolated reproducible reports

Added `src/vrp/experiments/real_vs_model.py` and `make real-comparison` to regenerate both
`reports/real_options_24_cycles/` and `reports/simulated_bs/` from isolated processed
directories with frozen thresholds, mode provenance checks, and SHA-256 manifest.

## P1.1: fixed-capital returns and Sharpe definitions

Cycle returns are additive on fixed capital (INR 5,000,000); max drawdown includes initial
capital as the first peak. Both **option-P&L Sharpe (no RF subtraction)** and
**collateral-excess Sharpe (6.5% yield on unreserved capital minus 6.5% RF)** are reported.

## P1.2: scaled Ridge forecast

`StandardScaler` + `Ridge` is fitted on each training window only.
- `New: direct VRP prediction`: **0 skips** (executes 24 / 24).
- `New: combined Ridge`: **24 skips** (executes 0 / 24) at the frozen threshold.
- `Core 1 reference: Ridge VRP only`: **14 skips** (executes 10 / 24).

## P1.3: execution timing, liquidity, and slippage

- Signals use day-t close; added `t+1` execution variant.
- `lookup_option_quote` now enforces minimum contracts / open interest and logs rejections
  (observed on `2024-11-26 22050 PE`, `2026-04-01 21150 PE`, `2026-07-29 25850 CE`).
- Wide slippage sweep exported to `reports/real_options_24_cycles/slippage_sweep.csv`.

## P1.4: NSE paired HAC, block bootstrap Sharpe-diff CI, and Holm correction

Tested **13 strategies** together against `always_sell` (`reports/real_options_24_cycles/update_1/statistical_tests.csv`).
- **0 / 13** are significant after Holm correction at 5%.
- Only `Core 1: original filtered` has unadjusted HAC p < 0.05 (p = 0.0496, negative excess: -0.128 pp/month; Holm p = 0.645).
- `VIX-Nifty divergence`: +0.180 pp/month, HAC t = 1.10, p = 0.271, Holm p = 1.00, Sharpe diff +0.36 (95% block bootstrap CI: [0.00, +1.49]).
- `VIX momentum 10d`: +0.319 pp/month, HAC t = 1.40, p = 0.161, Holm p = 1.00, Sharpe diff +0.83 (95% block bootstrap CI: [-0.17, +1.87]).

## P1.5: concentration diagnostics (leave-one-out / leave-two-out)

Exported to `reports/real_options_24_cycles/update_1/concentration_summary.csv` and
`leave_one_out.csv`. Excess P&L over `always_sell` is highly concentrated in `2026-03` and
`2026-11`:
- `VIX-Nifty divergence`: total excess **+INR 216,589**; **100%** comes from skipping
  `2026-03` alone (leave-one-out remaining: **INR 0**).
- `Downside-risk filter`: total excess **+INR 220,177**; leave-two-out (`2026-03`, `2026-04`)
  remaining: **INR 0**.
- `VIX momentum 10d`: total excess **+INR 382,384**; leave-two-out (`2026-03`, `2026-11`)
  remaining: **-INR 80,570** (turns negative!).
- `VIX momentum 21d`: total excess **+INR 323,210**; leave-two-out (`2026-03`, `2026-11`)
  remaining: **-INR 139,744** (turns negative!).
- `Ridge VRP only`: total excess **+INR 195,096**; leave-one-out (`2026-11`) remaining:
  **-INR 51,268** (turns negative!).

## P2: Black-76 pricing error, margin stress, and matched-notional scaling

- **Black-76 vs market ATM straddle** (`reports/real_options_24_cycles/black76_vs_market_errors.csv`):
  Mean model minus market error is **+42.03 pts** (mean absolute error **45.44 pts**) across
  all 24 executed cycles. Note: futures rows were absent in the processed options parquet so
  `forward_source` fell back to `spot_carry_proxy` (`F = S * exp(r*T)`), where Black-76 equals
  spot Black-Scholes by put-call parity.
- **Intra-cycle margin stress** (`reports/real_options_24_cycles/margin_stress_summary.csv` and
  `daily_mtm_path.csv`): Fixed expiry-day valuation to use intrinsic value (NSE UDiFF
  bhavcopy stores underlying final settlement price in `settle_price` on expiry day).
  Worst intra-cycle MTM loss: **-INR 246,103** on `2026-11-23`; peak margin proxy:
  **INR 785,273** on `2025-12-01` (15.7% of INR 5M capital).
  In `2025-03`, worst intra-cycle loss (-INR 142,230 on `2025-03-25`) exceeded terminal net
  loss (-INR 124,905).
- **Matched average notional** (`reports/real_options_24_cycles/matched_notional_comparison.csv`):
  Scaling `always_sell` by the fixed rule `mean_notional(vix_scaled) / mean_notional(always_sell) = 4.69x`
  gives avg notional INR 15.10M for both:
  - Always sell (matched): **-INR 459,192** (option-P&L Sharpe **-0.15**, max DD **-23.17%**)
  - VIX scaled: **-INR 547,871** (option-P&L Sharpe **-0.17**, max DD **-24.58%**)
  VIX scaling **underperforms** always-sell even at matched average notional.
