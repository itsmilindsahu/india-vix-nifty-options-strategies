"""Rolling VIX Z-Score: Strictly backward-looking signal."""

from typing import Optional
import numpy as np
import pandas as pd


def compute_vix_zscore(
    vix_series: pd.Series,
    window: int = 252,
    min_periods: int = 60,
) -> pd.Series:
    """
    Compute rolling VIX z-score:
    Z_t = (VIX_t - mean_{W}(VIX)) / std_{W}(VIX)
    
    STRICTLY BACKWARD-LOOKING:
    Calculated using rolling window over past data including current day close.
    Contains no future data.
    """
    rolling = vix_series.rolling(window=window, min_periods=min_periods)
    mean = rolling.mean()
    std = rolling.std()

    # Avoid division by zero
    std_safe = np.where(std > 1e-6, std, np.nan)
    zscore = (vix_series - mean) / std_safe

    return pd.Series(zscore, index=vix_series.index, name=f"vix_zscore_{window}d")

