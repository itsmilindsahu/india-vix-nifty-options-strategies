import numpy as np

from vrp.strategies.rules import evaluate_filtered, evaluate_vix_scaled


def test_vix_scaled_position_size_changes_across_anchor():
    below_anchor = evaluate_vix_scaled(
        vix_level=7.5,
        base_lots=10,
        vix_anchor=15.0,
    )
    at_anchor = evaluate_vix_scaled(
        vix_level=15.0,
        base_lots=10,
        vix_anchor=15.0,
    )
    above_anchor = evaluate_vix_scaled(
        vix_level=30.0,
        base_lots=10,
        vix_anchor=15.0,
    )

    assert below_anchor.num_lots == 5
    assert at_anchor.num_lots == 10
    assert above_anchor.num_lots == 20


def test_filtered_rule_treats_nan_signal_as_warmup_skip():
    decision = evaluate_filtered(
        vix_zscore=np.nan,
        predicted_vrp=0.1,
        zscore_threshold=0.5,
        predicted_vrp_threshold=0.0,
    )

    assert not decision.should_trade
    assert decision.num_lots == 0
    assert "warm-up" in decision.reason


def test_vix_scaled_rule_treats_missing_vix_as_warmup_skip():
    decision = evaluate_vix_scaled(
        vix_level=np.nan,
        base_lots=10,
        vix_anchor=15.0,
    )

    assert not decision.should_trade
    assert decision.num_lots == 0
    assert "warm-up" in decision.reason
