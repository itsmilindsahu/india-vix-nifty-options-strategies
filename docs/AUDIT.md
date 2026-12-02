# Phase 1 Audit

## Scope and Mode

This is a Core 1-only audit. No Core 2 or Core 3 behavior was changed or added.

The pipeline ran in **[SYNTHETIC] mode** because real files were absent from `data/raw/`.
All simulated option premiums and simulated backtest outputs are synthetic, not NSE prices.

## Baseline Runs

- **Environment:** Python 3.12.10 virtual environment at `.venv`
- **Dependencies:** `python -m pip install -e ".[dev]"` completed successfully.
- **Tests:** `python -m pytest tests -v --tb=short`
  - Result: **26 passed**, 78 warnings, 0 failures.
  - The warnings were Pandas 4 deprecation warnings for `Series.dt.weekday`.
- **Pipeline:** `python -m vrp.pipeline`
  - Result: **completed successfully**.
  - Mode: **[SYNTHETIC]**; reports were written to `reports/`.
  - Condor logs showed many cycles skipped because synthetic 4-leg quotes were unavailable.

## Suspected Problem Findings

| ID | Suspected problem | Finding | Evidence |
|---|---|---|---|
| a | Equity curve and max drawdown use `return_on_margin` rather than fixed-capital return | **Yes** | [metrics.py](../src/vrp/backtest/metrics.py#L83) compounds `rets` supplied by the engine. The engine passes `executed["return_on_margin"]` at [engine.py](../src/vrp/backtest/engine.py#L227), while `return_on_capital` is separately populated at [sizing.py](../src/vrp/strategies/sizing.py#L61) but is not used for performance metrics or the report figures. |
| b | Integer lot rounding makes `vix_scaled` nearly identical to `always_sell` | **Yes** | [rules.py](../src/vrp/strategies/rules.py#L82) rounds the scaled lot count to an integer and has a floor of one lot. Runtime synthetic counts for 84 cycles were 48 at 2 lots, 17 at 4, 13 at 3, and 6 at 1; `always_sell` has 84 at 2 lots. The headline synthetic net returns were effectively identical: always_sell -14.08% versus vix_scaled -14.07%. |
| c | Iron condor skips almost every cycle due to the 4-leg availability check | **Yes** | [condor.py](../src/vrp/strategies/condor.py#L79) looks up all four legs and [condor.py](../src/vrp/strategies/condor.py#L99) aborts on the first missing or zero-priced leg. The pipeline run skipped condors throughout the synthetic 2018-2024 period and produced only 1 executed synthetic condor trade. |
| d | Z-score and predicted VRP use 0.0 warm-up fills instead of NaN | **Yes** | Z-score warm-up is naturally NaN in [predict.py](../src/vrp/signals/predict.py#L51) and [zscore.py](../src/vrp/signals/zscore.py#L27), but [engine.py](../src/vrp/backtest/engine.py#L101) converts missing z-scores to `0.0`. The predictor explicitly returns `0.0` when training is insufficient or the current features are missing at [predict.py](../src/vrp/signals/predict.py#L112) and [predict.py](../src/vrp/signals/predict.py#L129). Runtime synthetic warm-up had 7 zero predicted-VRP fallbacks among 84 entry cycles. |
| e | VIX squared 30-calendar-day horizon and realized 30-calendar-day window annualized by 252 are consistent | **Yes** | [vrp.py](../src/vrp/signals/vrp.py#L80) sets implied variance to `(VIX/100)^2`. [vrp.py](../src/vrp/signals/vrp.py#L14) uses a next-30-calendar-day return window, and [vrp.py](../src/vrp/signals/vrp.py#L44) annualizes that variance using `252/n_trading` after multiplying by the sum of squared trading-day log returns. The horizon and annualization convention are internally consistent. |
| f | Entry/exit date mapping contains possible look-ahead | **No finding of mapping look-ahead** | [calendar.py](../src/vrp/data/calendar.py#L88) derives the actual entry as the first trading date on/after the target and before expiry; [calendar.py](../src/vrp/data/calendar.py#L90) excludes the expiry itself. [engine.py](../src/vrp/backtest/engine.py#L89) executes against `entry_actual_date` and [engine.py](../src/vrp/backtest/engine.py#L92) looks up entry and expiry cash prices only from the cycle dates. The straddle and condor entry option quotes are looked up for the entry date and exit intrinsic values are computed at expiry. [predict.py](../src/vrp/signals/predict.py#L105) also requires VRP labels to be fully matured 30 calendar days before the prediction date. |
