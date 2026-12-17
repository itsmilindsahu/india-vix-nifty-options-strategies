"""Strategy Execution Rules: Always Sell, Filtered, and VIX-Scaled."""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class RuleDecision:
    """Outcome of evaluating an execution rule at entry date."""
    should_trade: bool
    num_lots: int
    rule_name: str
    reason: str


def evaluate_always_sell(base_lots: int = 2) -> RuleDecision:
    """Rule A: Unconditional selling in every monthly cycle."""
    return RuleDecision(
        should_trade=True,
        num_lots=base_lots,
        rule_name="always_sell",
        reason="Unconditional execution",
    )


def evaluate_filtered(
    vix_zscore: float,
    predicted_vrp: float,
    zscore_threshold: float = 0.5,
    predicted_vrp_threshold: float = 0.002,
    condition: str = "or",
    base_lots: int = 2,
) -> RuleDecision:
    """
    Rule B: Filtered execution.
    Trades only when volatility conditions are favorable:
    - zscore condition: VIX z-score > zscore_threshold
    - predicted VRP condition: predicted VRP > predicted_vrp_threshold
    Condition 'or' triggers if either holds.
    """
    if np.isnan(vix_zscore) or np.isnan(predicted_vrp):
        return RuleDecision(
            should_trade=False,
            num_lots=0,
            rule_name="filtered",
            reason="warm-up: required z-score or predicted VRP is unavailable",
        )

    z_pass = bool(vix_zscore > zscore_threshold) if not np.isnan(vix_zscore) else False
    vrp_pass = bool(predicted_vrp > predicted_vrp_threshold) if not np.isnan(predicted_vrp) else False

    if condition == "or":
        should_trade = z_pass or vrp_pass
    elif condition == "and":
        should_trade = z_pass and vrp_pass
    elif condition == "zscore_only":
        should_trade = z_pass
    elif condition == "vrp_only":
        should_trade = vrp_pass
    else:
        raise ValueError(f"Unknown filter condition mode: {condition}")

    reason = f"Filter evaluation (condition={condition}): z_pass={z_pass} (z={vix_zscore:.2f} > {zscore_threshold}), vrp_pass={vrp_pass} (vrp={predicted_vrp:.4f} > {predicted_vrp_threshold})"

    return RuleDecision(
        should_trade=should_trade,
        num_lots=base_lots if should_trade else 0,
        rule_name="filtered",
        reason=reason,
    )


def evaluate_vix_scaled(
    vix_level: float,
    base_lots: int = 2,
    vix_anchor: float = 15.0,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
) -> RuleDecision:
    """
    Rule C: Dynamic sizing scaled monotonically with VIX level:
    size = round(base_lots * clip(VIX / vix_anchor, min_scale, max_scale))
    """
    if np.isnan(vix_level):
        return RuleDecision(
            should_trade=False,
            num_lots=0,
            rule_name="vix_scaled",
            reason="warm-up: VIX level is unavailable",
        )
    if vix_level <= 0:
        raise ValueError("vix_level must be positive")

    multiplier = float(np.clip(vix_level / vix_anchor, min_scale, max_scale))

    scaled_lots = max(1, int(round(base_lots * multiplier)))
    reason = f"Scaled lots = round({base_lots} * clip({vix_level:.2f}/{vix_anchor}, {min_scale}, {max_scale})) = {scaled_lots} lots"

    return RuleDecision(
        should_trade=True,
        num_lots=scaled_lots,
        rule_name="vix_scaled",
        reason=reason,
    )


def evaluate_vix_scaled_neutral(
    vix_level: float,
    base_lots: int = 2,
    vix_anchor: float = 15.0,
    min_scale: float = 0.5,
    max_scale: float = 1.5,
) -> RuleDecision:
    """VIX scaling capped by the average leverage of the always-sell baseline."""
    decision = evaluate_vix_scaled(
        vix_level=vix_level,
        base_lots=base_lots,
        vix_anchor=vix_anchor,
        min_scale=min_scale,
        max_scale=max_scale,
    )
    if not decision.should_trade:
        return decision
    return RuleDecision(
        should_trade=True,
        num_lots=max(1, decision.num_lots),
        rule_name="vix_scaled_neutral",
        reason=f"Leverage-neutral sizing; {decision.reason}",
    )

