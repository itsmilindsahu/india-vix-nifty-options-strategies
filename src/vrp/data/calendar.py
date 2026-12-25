"""Empirical Expiry Calendar and Lot Size Resolution derived from Bhavcopy data."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import yaml


def monthly_expiry_dates(
    trading_calendar: pd.DatetimeIndex,
    monthly_expiry_rules: Optional[List[dict]] = None,
) -> List[pd.Timestamp]:
    """Scheduled NIFTY monthly expiry dates with holiday rollback.

    Monthly contracts used the last Thursday through August 2025 and the last
    Tuesday from September 2025. A holiday expiry rolls back to the prior
    trading date, using the supplied observed trading calendar.
    """
    dates = pd.DatetimeIndex(trading_calendar).normalize().unique().sort_values()
    if dates.empty:
        return []
    rules = monthly_expiry_rules or [
        {"effective_from": "2000-01-01", "effective_to": "2025-08-31", "weekday": "Thursday"},
        {"effective_from": "2025-09-01", "effective_to": "2099-12-31", "weekday": "Tuesday"},
    ]
    weekday_numbers = {name: number for number, name in enumerate(
        ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    )}
    results: List[pd.Timestamp] = []
    for month in pd.period_range(dates[0].to_period("M"), dates[-1].to_period("M"), freq="M"):
        month_end = month.end_time.normalize()
        matching_rules = [
            rule for rule in rules
            if pd.Timestamp(rule["effective_from"]) <= month_end
            and pd.Timestamp(rule["effective_to"]) >= month.start_time.normalize()
        ]
        if len(matching_rules) != 1:
            raise ValueError(f"Expected one monthly expiry rule for {month}, found {len(matching_rules)}")
        weekday_name = str(matching_rules[0]["weekday"]).title()
        if weekday_name not in weekday_numbers:
            raise ValueError(f"Unknown monthly expiry weekday: {weekday_name}")
        weekday = weekday_numbers[weekday_name]
        scheduled = month.end_time.normalize()
        while scheduled.weekday() != weekday:
            scheduled -= pd.Timedelta(days=1)
        if scheduled > dates[-1]:
            continue
        prior_trading_days = dates[(dates <= scheduled) & (dates.to_period("M") == month)]
        if len(prior_trading_days):
            results.append(pd.Timestamp(prior_trading_days[-1]))
    return results


def monthly_entry_dates(
    trading_calendar: pd.DatetimeIndex,
    expiries: List[pd.Timestamp],
    target_offset_days: int = 30,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Pair monthly expiries with first feasible entries and prevent overlap."""
    dates = pd.DatetimeIndex(trading_calendar).normalize().unique().sort_values()
    pairs: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    previous_expiry: Optional[pd.Timestamp] = None
    for expiry in expiries:
        target = pd.Timestamp(expiry) - pd.Timedelta(days=target_offset_days)
        if previous_expiry is not None:
            target = max(target, previous_expiry + pd.Timedelta(days=1))
        valid = dates[(dates >= target) & (dates < expiry)]
        previous_expiry = pd.Timestamp(expiry)
        if len(valid):
            pairs.append((pd.Timestamp(expiry), pd.Timestamp(valid[0])))
    return pairs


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
    Uses the exchange monthly expiry schedule in config/data.yaml.
    """

    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        self.lot_size_schedule: List[dict] = []
        self.monthly_expiry_schedule: List[dict] = []
        if config_path:
            self._load_config(config_path)

    def _load_config(self, config_path: Union[str, Path]) -> None:
        path = Path(config_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                self.lot_size_schedule = data.get("lot_sizes", [])
                self.monthly_expiry_schedule = data.get("monthly_expiry_rules", [])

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

        # Observed option/future expiries only validate the explicit scheduled
        # monthly expiry calendar. Final weekly expiries cannot win by being
        # the maximum expiry observed in a month.
        observed_option_expiries = set(pd.to_datetime(bhavcopy_df["expiry"].unique()).normalize())

        # Unique trading dates in dataset
        if trading_calendar is None or len(trading_calendar) == 0:
            trading_dates = pd.DatetimeIndex(pd.to_datetime(bhavcopy_df["date"].unique())).sort_values()
        else:
            trading_dates = pd.DatetimeIndex(trading_calendar).sort_values()

        scheduled_expiries = monthly_expiry_dates(trading_dates, self.monthly_expiry_schedule or None)
        futures_expiries = bhavcopy_df.attrs.get("nifty_future_expiries")
        if futures_expiries is not None:
            futures_expiries = set(pd.to_datetime(list(futures_expiries)).normalize())

        cycles: List[ExpiryCycle] = []
        selected_expiries = [
            expiry for expiry in scheduled_expiries
            if expiry in observed_option_expiries
            and (futures_expiries is None or expiry in futures_expiries)
        ]
        cycle_dates = monthly_entry_dates(trading_dates, selected_expiries, target_offset_days)
        for exp_date, entry_actual in cycle_dates:
            cycle_id = str(exp_date.to_period("M"))
            target_entry = exp_date - pd.Timedelta(days=target_offset_days)
            if cycles and entry_actual <= cycles[-1].expiry_date:
                raise AssertionError(
                    f"Monthly cycles overlap: {cycles[-1].cycle_id} expires "
                    f"{cycles[-1].expiry_date.date()} and {cycle_id} enters {entry_actual.date()}"
                )

            if entry_actual >= exp_date:
                continue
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

