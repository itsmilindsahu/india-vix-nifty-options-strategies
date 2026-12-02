"""VRP and Volatility Signal Generation."""

from vrp.signals.vrp import (
    breakdown_vrp_by_year,
    compute_realized_variance,
    compute_vrp,
    summarize_vrp_distribution,
)
from vrp.signals.zscore import compute_vix_zscore
from vrp.signals.predict import (
    WalkForwardVrpPredictor,
    build_signal_features,
    compute_trailing_realized_variance,
)

__all__ = [
    "compute_realized_variance",
    "compute_vrp",
    "summarize_vrp_distribution",
    "breakdown_vrp_by_year",
    "compute_vix_zscore",
    "compute_trailing_realized_variance",
    "build_signal_features",
    "WalkForwardVrpPredictor",
]

