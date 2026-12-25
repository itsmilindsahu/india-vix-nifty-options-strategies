"""Tests for empirical expiry calendar derivation and lot size schedule."""

import pytest
import pandas as pd
from vrp.data.calendar import ExpiryCalendar
from vrp.data.simulated_options import _monthly_expiry_dates


def test_lot_size_lookup(config_data_path):
    cal = ExpiryCalendar(config_data_path)

    # 2014: 50
    assert cal.get_lot_size(pd.Timestamp("2014-05-15")) == 50

    # 2018: 75
    assert cal.get_lot_size(pd.Timestamp("2018-08-20")) == 75

    # 2022: 50
    assert cal.get_lot_size(pd.Timestamp("2022-10-10")) == 50

    # June 2024: 25
    assert cal.get_lot_size(pd.Timestamp("2024-06-15")) == 25

    expected = {
        "2015-10-29": 50,
        "2015-11-26": 75,
        "2021-06-24": 75,
        "2021-07-29": 50,
        "2024-11-28": 25,
        "2024-12-26": 25,
        "2025-01-30": 25,
        "2025-02-27": 75,
        "2025-12-30": 75,
        "2026-01-27": 65,
    }
    for expiry, lot_size in expected.items():
        assert cal.get_lot_size(pd.Timestamp(expiry)) == lot_size

    with pytest.raises(ValueError, match="No lot size schedule"):
        cal.get_lot_size(pd.Timestamp("1900-01-01"))


def test_lot_size_uses_contract_expiry_not_entry(config_data_path):
    cal = ExpiryCalendar(config_data_path)

    assert cal.get_lot_size(pd.Timestamp("2025-12-30")) == 75
    assert cal.get_lot_size(pd.Timestamp("2026-01-27")) == 65

    mock_bhavcopy = pd.DataFrame({
        "date": [pd.Timestamp("2025-11-27"), pd.Timestamp("2025-12-29")],
        "expiry": [pd.Timestamp("2025-12-30"), pd.Timestamp("2026-01-27")],
    })
    trading_dates = pd.DatetimeIndex([
        pd.Timestamp("2025-11-27"),
        pd.Timestamp("2025-12-29"),
        pd.Timestamp("2025-12-30"),
        pd.Timestamp("2025-12-31"),
        pd.Timestamp("2026-01-27"),
    ])

    cycles = cal.derive_monthly_cycles(
        mock_bhavcopy,
        trading_calendar=trading_dates,
        target_offset_days=30,
    )
    by_id = {cycle.cycle_id: cycle for cycle in cycles}
    assert by_id["2025-12"].lot_size == 75
    assert by_id["2026-01"].lot_size == 65


def test_monthly_expiry_derivation_and_holiday_shift(config_data_path):
    # Construct mock bhavcopy with weekly and monthly expiries, including a holiday-shifted expiry (Wednesday)
    trading_dates = pd.date_range("2023-01-01", "2023-03-31", freq="B")
    trading_dates = trading_dates[trading_dates != pd.Timestamp("2023-01-26")]
    mock_bhavcopy = pd.DataFrame({
        "date": [pd.Timestamp("2023-01-02")] * 6,
        "expiry": [
            pd.Timestamp("2023-01-12"),  # weekly
            pd.Timestamp("2023-01-19"),  # weekly
            pd.Timestamp("2023-01-25"),  # holiday shifted monthly (Wed, Republic day eve)
            pd.Timestamp("2023-02-09"),  # weekly
            pd.Timestamp("2023-02-23"),  # standard monthly (Thu)
            pd.Timestamp("2023-03-30"),  # standard monthly (Thu)
        ],
        "strike": [18000.0] * 6,
        "option_type": ["CE"] * 6,
        "settle_price": [100.0] * 6,
    })

    cal = ExpiryCalendar(config_data_path)
    cycles = cal.derive_monthly_cycles(mock_bhavcopy, trading_calendar=trading_dates, target_offset_days=30)

    assert len(cycles) == 3
    c1, c2, c3 = cycles

    assert c1.cycle_id == "2023-01"
    assert c1.expiry_date == pd.Timestamp("2023-01-25")
    assert c1.is_holiday_shifted is True
    assert c1.weekday_name == "Wednesday"

    assert c2.cycle_id == "2023-02"
    assert c2.expiry_date == pd.Timestamp("2023-02-23")
    assert c2.is_holiday_shifted is False
    assert c2.weekday_name == "Thursday"

    assert c3.cycle_id == "2023-03"
    assert c3.expiry_date == pd.Timestamp("2023-03-30")
    assert c3.is_holiday_shifted is False


def test_simulated_and_empirical_calendar_share_tuesday_rule():
    trading_dates = pd.date_range("2025-08-01", "2025-10-31", freq="B")
    expiries = _monthly_expiry_dates(trading_dates)

    assert pd.Timestamp("2025-08-28") in expiries
    assert pd.Timestamp("2025-09-30") in expiries
    assert pd.Timestamp("2025-10-28") in expiries


def test_monthly_cycles_do_not_overlap_after_holiday_shift(config_data_path):
    cal = ExpiryCalendar(config_data_path)
    trading_dates = pd.date_range("2025-03-01", "2025-05-31", freq="B")
    # April and May contain weekly expiries as well as their monthly expiry.
    rows = []
    for expiry in (pd.Timestamp("2025-04-17"), pd.Timestamp("2025-04-24"),
                   pd.Timestamp("2025-05-08"), pd.Timestamp("2025-05-15"),
                   pd.Timestamp("2025-05-22"), pd.Timestamp("2025-05-29")):
        rows.append({"date": pd.Timestamp("2025-03-31"), "expiry": expiry,
                     "strike": 22500.0, "option_type": "CE", "settle_price": 100.0})
    cycles = cal.derive_monthly_cycles(
        pd.DataFrame(rows), trading_calendar=trading_dates, target_offset_days=30
    )
    assert [c.expiry_date for c in cycles] == [pd.Timestamp("2025-04-24"), pd.Timestamp("2025-05-29")]
    assert cycles[1].entry_actual_date > cycles[0].expiry_date

