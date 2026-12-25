"""Predictive VRP Model: Walk-forward Ridge/OLS forecasting forward VRP with strict zero lookahead."""

from typing import List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def compute_trailing_realized_variance(
    cash_series: pd.Series,
    window_trading_days: int = 21,
    annualization_days: int = 252,
) -> pd.Series:
    """
    Compute trailing backward-looking realized variance over past `window_trading_days`:
    RV_{t-21, t} = (252 / 21) * sum_{k=0}^{20} r_{t-k}^2
    Strictly past data only.
    """
    log_ret = np.log(cash_series / cash_series.shift(1))
    rolling_sum_sq = (log_ret ** 2).rolling(window=window_trading_days, min_periods=window_trading_days).sum()
    trailing_rv = (annualization_days / window_trading_days) * rolling_sum_sq
    return pd.Series(trailing_rv, index=cash_series.index, name=f"trailing_rv_{window_trading_days}d")


def build_signal_features(
    cash_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    zscore_window: int = 252,
    trailing_rv_window: int = 21,
) -> pd.DataFrame:
    """
    Construct all pre-trade predictive features available at the close of trading day t:
    1. vix_level: VIX_t
    2. vix_zscore: Rolling Z-score of VIX over past 252 days
    3. trailing_rv_21d: Backward-looking 21-day realized variance
    4. vix_change_5d: VIX_t - VIX_{t-5}
    
    Zero future information is present in these features.
    """
    merged = pd.merge(
        cash_df[["date", "close"]].rename(columns={"close": "cash_close"}),
        vix_df[["date", "close"]].rename(columns={"close": "vix_close"}),
        on="date",
        how="inner",
    ).sort_values("date").reset_index(drop=True)

    # 1. vix_level
    merged["vix_level"] = merged["vix_close"]

    # 2. vix_zscore
    rolling_vix = merged["vix_close"].rolling(window=zscore_window, min_periods=60)
    merged["vix_zscore"] = (merged["vix_close"] - rolling_vix.mean()) / rolling_vix.std().replace(0, np.nan)

    # 3. trailing_rv_21d
    merged["trailing_rv_21d"] = compute_trailing_realized_variance(
        merged["cash_close"], window_trading_days=trailing_rv_window
    )

    # 4. vix_change_5d
    merged["vix_change_5d"] = merged["vix_close"] - merged["vix_close"].shift(5)

    return merged


class WalkForwardVrpPredictor:
    """
    Walk-forward predictive model for VRP.
    Guarantees strict zero lookahead by ensuring training target VRP_s
    is only included if the 30-day forward window has fully realized:
    s + 30 calendar days <= t.
    """

    def __init__(
        self,
        model_type: str = "ridge",
        alpha: float = 1.0,
        min_train_samples: int = 60,
    ):
        self.model_type = model_type.lower()
        self.alpha = alpha
        self.min_train_samples = min_train_samples
        self.feature_names = ["vix_level", "vix_zscore", "trailing_rv_21d", "vix_change_5d"]
        self.fitted_model = None

    def predict_at_date(
        self,
        features_df: pd.DataFrame,
        vrp_target_df: pd.DataFrame,
        current_date: pd.Timestamp,
        calendar_lag_days: int = 30,
    ) -> float:
        """
        Fit model on all fully matured VRP labels available strictly before current_date,
        and predict forward VRP for current_date.
        """
        # Mature cutoff: target date s must be <= current_date - calendar_lag_days
        mature_cutoff = current_date - pd.Timedelta(days=calendar_lag_days)

        # Merge features and target
        merged = pd.merge(
            features_df[["date"] + self.feature_names],
            vrp_target_df[["date", "vrp"]],
            on="date",
            how="inner",
        ).sort_values("date")

        # Training set: completed targets where date <= mature_cutoff
        train = merged[(merged["date"] <= mature_cutoff) & merged["vrp"].notna()].dropna(subset=self.feature_names)

        if len(train) < self.min_train_samples:
            return float("nan")

        X_train = train[self.feature_names].values
        y_train = train["vrp"].values

        # Select model
        if self.model_type == "ridge":
            model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        else:
            model = LinearRegression()

        model.fit(X_train, y_train)
        self.fitted_model = model

        # Get features for current_date
        cur_row = features_df[features_df["date"] == current_date]
        if cur_row.empty or cur_row[self.feature_names].isna().any().any():
            return float("nan")

        x_cur = cur_row[self.feature_names].values
        pred_vrp = float(model.predict(x_cur)[0])
        return pred_vrp

