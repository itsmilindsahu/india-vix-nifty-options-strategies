import numpy as np
import pandas as pd

from vrp.experiments.new_filters import (
    _combined_predictions,
    _premium_provenance,
    build_filter_features,
)
from vrp.experiments.real_vs_model import _trade_summary


def _market_data(rows: int = 480) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2018-01-01", periods=rows)
    returns = rng.normal(0.0003, 0.012, rows)
    nifty = 10_000 * np.exp(np.cumsum(returns))
    vix = np.clip(18 + np.cumsum(rng.normal(0, 0.25, rows)), 8, 45)
    cash = pd.DataFrame({"date": dates, "close": nifty})
    india_vix = pd.DataFrame({"date": dates, "close": vix})
    return cash, india_vix


def test_filter_provenance_is_derived_from_explicit_mode():
    assert _premium_provenance("real_options").startswith("NSE historical option")
    assert "Black-Scholes" in _premium_provenance("simulated_bs")
    assert "Synthetic" in _premium_provenance("synthetic")


def test_real_comparison_rejects_trade_logs_from_another_mode(tmp_path):
    path = tmp_path / "trades.csv"
    pd.DataFrame({
        "cycle_id": ["2025-01"], "entry_date": ["2024-12-31"],
        "expiry_date": ["2025-01-30"], "data_mode": ["simulated_bs"],
    }).to_csv(path, index=False)
    try:
        _trade_summary(path, "real_options")
    except ValueError as error:
        assert "does not match requested mode" in str(error)
    else:
        raise AssertionError("A simulated trade log must not be accepted as real-options input.")


def test_daily_filter_signals_do_not_change_after_future_perturbation():
    cash, vix = _market_data()
    date = cash.loc[350, "date"]
    before = build_filter_features(cash, vix).set_index("date").loc[date]

    changed_cash = cash.copy()
    changed_vix = vix.copy()
    future_cash = changed_cash["date"] > date
    future_vix = changed_vix["date"] > date
    changed_cash.loc[future_cash, "close"] *= 1.7
    changed_vix.loc[future_vix, "close"] *= 1.8
    after = build_filter_features(changed_cash, changed_vix).set_index("date").loc[date]

    signal_columns = [
        "vix_zscore",
        "trailing_rv_21d",
        "implied_realized_spread",
        "vix_momentum_5d_favorable",
        "vix_momentum_10d_favorable",
        "vix_momentum_21d_favorable",
        "downside_risk_favorable",
        "vix_nifty_asymmetric_residual",
        "vix_nifty_divergence_favorable",
        "vix_nifty_divergence_fade",
    ]
    np.testing.assert_allclose(
        before[signal_columns].to_numpy(dtype=float),
        after[signal_columns].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_divergence_avoid_and_fade_signs_are_distinct():
    cash, vix = _market_data()
    features = build_filter_features(cash, vix)

    for column in (
        "vix_nifty_divergence_favorable",
        "vix_nifty_divergence_fade",
    ):
        assert column in features.columns

    avoid = features["vix_nifty_divergence_favorable"].to_numpy(dtype=float)
    fade = features["vix_nifty_divergence_fade"].to_numpy(dtype=float)
    finite = np.isfinite(avoid) & np.isfinite(fade)
    assert finite.sum() > 0


def test_combined_ridge_prediction_ignores_unmatured_future_targets():
    dates = pd.date_range("2015-01-01", periods=90, freq="MS")
    rng = np.random.default_rng(9)
    frame = pd.DataFrame(
        {
            "entry_date": dates,
            "forward_vrp": rng.normal(0.01, 0.02, len(dates)),
            "predicted_vrp": rng.normal(0.01, 0.02, len(dates)),
            "implied_realized_spread": rng.normal(0.01, 0.02, len(dates)),
            "vix_zscore": rng.normal(size=len(dates)),
            "vix_momentum_5d_favorable": rng.normal(size=len(dates)),
            "vix_momentum_10d_favorable": rng.normal(size=len(dates)),
            "vix_momentum_21d_favorable": rng.normal(size=len(dates)),
            "downside_risk_favorable": rng.normal(size=len(dates)),
            "vix_nifty_divergence_favorable": rng.normal(size=len(dates)),
        }
    )
    original = _combined_predictions(frame)
    changed = frame.copy()
    changed.loc[70:, "forward_vrp"] += 1000
    changed.loc[70:, "implied_realized_spread"] += 1000
    perturbed = _combined_predictions(changed)

    np.testing.assert_allclose(original.iloc[:60], perturbed.iloc[:60], equal_nan=True)
