# Core 1 Backtest Assumptions

## Variance risk premium horizon

For an observation at trading date \(t\), India VIX is treated as an annualized
30-calendar-day implied volatility. Its implied variance is:

\[
\mathrm{IVar}_t = \left(\frac{\mathrm{IndiaVIX}_t}{100}\right)^2.
\]

The forward realized-variance label uses the same 30-calendar-day horizon. For
each Nifty close-to-close log return
\(r_i = \ln(S_i / S_{i-1})\) whose ending date lies in
\((t, t + 30\text{ calendar days}]\), let \(n\) be the number of available
trading-day returns. With the default `demean: false` and \(n \ge 5\):

\[
\mathrm{RV}_{t,t+30} = \frac{252}{n}\sum_{i=1}^{n} r_i^2.
\]

When `demean: true`, the implementation instead uses
\(\frac{252}{n}\sum_{i=1}^{n}(r_i-\bar r)^2\). Windows with fewer than five
returns are undefined (`NaN`). The variance-risk-premium label is:

\[
\mathrm{VRP}_t = \mathrm{IVar}_t - \mathrm{RV}_{t,t+30}.
\]

Thus both quantities are annualized variance measures over the same forward
calendar horizon, with realized variance annualized using 252 trading days.
`VRP_t` is an ex-post target: its forward returns are only eligible for model
training after the 30-calendar-day outcome window has fully elapsed. Features
at entry date \(t\) use observations available through \(t\) only.

## Backtest capital and returns

Trade `return_on_capital` is net P&L divided by the configured fixed capital;
gross returns use gross P&L divided by that same fixed capital. `return_on_margin`
is retained as a descriptive trade-log field only. Equity, annualized return,
volatility, Sharpe, and drawdown use fixed-capital returns. Skipped cycles
contribute zero returns and remain in the monthly performance series.

The final holdout is the configured number of most recent complete monthly
cycles (24 by default). If the history cannot support the configured
minimum-training window, holdout, walk-forward step, and four-cycle buffer,
the pipeline reduces the minimum training window, then reduces the holdout to
at most 20% of available cycles if needed. The short-history training window
is bounded below by 12 cycles. Actual window sizes are reported in
`summary.json`; the pipeline errors rather than emitting results if it cannot
form a development and held-out split. Thresholds are selected only from
development cycles whose expiry is before the first held-out cycle's entry
date; historical features and matured labels remain available to compute
causal signals in the holdout.

## Data provenance

The `data_mode` is carried into report tables, figure titles, and
`summary.json`. `simulated_bs` uses real VIX and Nifty observations but
Black-Scholes-computed option premiums; those premiums are not NSE prices.
`real_options` requires NSE bhavcopy quotes. `synthetic` uses simulated market
inputs.
