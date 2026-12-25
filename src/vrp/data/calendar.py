"""Empirical Expiry Calendar and Lot Size Resolution derived from Bhavcopy data."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import yaml


@dataclass
class ExpiryCycle:
    """Represents a single monthly expiry cycle."""
    cycle_id: str                      # 'YYYY-MM'
    expiry_date: pd.Timestamp           # Expiry date (last expiry of month in data)
    entry_target_date: pd.Timestamp     # Target ~30 calendar days prior
    entry_actual_date: pd.Timestamp     # First actual trading day on or after entry_target_date
    calendar_days_to_expiry: int       # Total calendar days between entry and expiry
    trading_days_to_expiry: int        # Number of trading days in cycle
    is_holiday_shifted: bool           # True if expiry day is not Thursday (or standard day)
    weekday_name: str                  # Monday, Tuesday, Wednesday, Thursday, Friday
    lot_size: int                      # Contract lot size applicable for this cycle


class ExpiryCalendar:
    """
    Derives the empirical monthly expiry calendar directly from trading data.
    Does not assume hard-coded weekday rules.
    """

    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        self.lot_size_schedule: List[dict] = []
        if config_path:
            self._load_config(config_path)

    def _load_config(self, config_path: Union[str, Path]) -> None:
        path = Path(config_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                self.lot_size_schedule = data.get("lot_sizes", [])

    def get_lot_size(self, date: pd.Timestamp) -> int:
        """Retrieve historical Nifty 50 lot size for a given date."""
        dt_str = pd.to_datetime(date).strftime("%Y-%m-%d")
        for item in self.lot_size_schedule:
            start = item.get("effective_from", "1900-01-01")
            end = item.get("effective_to", "2099-12-31")
            if start <= dt_str <= end:
                return int(item.get("lot_size", 50))
        raise ValueError(f"No lot size schedule covers contract expiry date: {dt_str}")

    def derive_monthly_cycles(
        self,
        bhavcopy_df: pd.DataFrame,
        trading_calendar: Optional[pd.DatetimeIndex] = None,
        target_offset_days: int = 30,
    ) -> List[ExpiryCycle]:
        """
        Derive monthly expiry cycles empirically from options bhavcopy.
        Monthly expiry is defined as the maximum (last) expiry date occurring within each calendar month.
        """
        if bhavcopy_df.empty or "expiry" not in bhavcopy_df.columns:
            return []

        # Unique expiry dates present in bhavcopy
        expiries = pd.Series(pd.to_datetime(bhavcopy_df["expiry"].unique())).sort_values().reset_index(drop=True)

        # Unique trading dates in dataset
        if trading_calendar is None or len(trading_calendar) == 0:
            trading_dates = pd.DatetimeIndex(pd.to_datetime(bhavcopy_df["date"].unique())).sort_values()
        else:
            trading_dates = pd.DatetimeIndex(trading_calendar).sort_values()

        # Group expiries by year-month and take the last expiry in each month
        expiry_df = pd.DataFrame({"expiry": expiries})
        expiry_df["year_month"] = expiry_df["expiry"].dt.to_period("M").astype(str)
        monthly_expiries = expiry_df.groupby("year_month")["expiry"].max().reset_index()

        cycles: List[ExpiryCycle] = []
        for _, row in monthly_expiries.iterrows():
            cycle_id = str(row["year_month"])
            exp_date = pd.to_datetime(row["expiry"])

            # Target entry date is ~target_offset_days before expiry
            target_entry = exp_date - pd.Timedelta(days=target_offset_days)

            # Find actual entry date: first trading day >= target_entry and < exp_date
            valid_entry_days = trading_dates[(trading_dates >= target_entry) & (trading_dates < exp_date)]
            if len(valid_entry_days) == 0:
                continue

            entry_actual = valid_entry_days[0]
            cal_days = (exp_date - entry_actual).days

            # Count trading days in [entry_actual, exp_date]
            cycle_trading_days = len(trading_dates[(trading_dates >= entry_actual) & (trading_dates <= exp_date)])

            # Check if expiry day was shifted due to a trading holiday (traditional NSE expiry is Thursday = weekday 3)
            weekday_idx = exp_date.weekday()
            weekday_name = exp_date.strftime("%A")
            standard_weekday = 1 if exp_date >= pd.Timestamp("2025-09-01") else 3
            is_shifted = weekday_idx != standard_weekday

            # Contract specifications are keyed to the expiry date, not entry date.
            lot_size = self.get_lot_size(exp_date)

            cycles.append(
                ExpiryCycle(
                    cycle_id=cycle_id,
                    expiry_date=exp_date,
                    entry_target_date=target_entry,
                    entry_actual_date=entry_actual,
                    calendar_days_to_expiry=cal_days,
                    trading_days_to_expiry=cycle_trading_days,
                    is_holiday_shifted=is_shifted,
                    weekday_name=weekday_name,
                    lot_size=lot_size,
                )
            )

        return cycles

