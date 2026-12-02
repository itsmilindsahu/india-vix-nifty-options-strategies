"""Tests for synthetic market data generation and labeling."""

import pytest
import pandas as pd
from vrp.data.synthetic import SYNTHETIC_LABEL, generate_synthetic_market_data
from vrp.data.validate import (
    validate_cash_series,
    validate_options_bhavcopy,
    validate_vix_series,
)


def test_synthetic_data_structure_and_watermarks():
    cash_df, vix_df, options_df = generate_synthetic_market_data(
        start_date="2023-01-01",
        end_date="2023-06-30",
        seed=42,
        num_strikes_each_side=3,
    )

    # 1. Assert watermarks
    assert cash_df.attrs.get("is_synthetic") is True
    assert cash_df.attrs.get("label") == SYNTHETIC_LABEL
    assert (cash_df["is_synthetic"] == True).all()

    assert vix_df.attrs.get("is_synthetic") is True
    assert vix_df.attrs.get("label") == SYNTHETIC_LABEL
    assert (vix_df["is_synthetic"] == True).all()

    assert options_df.attrs.get("is_synthetic") is True
    assert options_df.attrs.get("label") == SYNTHETIC_LABEL
    assert (options_df["is_synthetic"] == True).all()

    # 2. Assert validation suite passes cleanly
    validate_cash_series(cash_df)
    validate_vix_series(vix_df)
    validate_options_bhavcopy(options_df)

    # 3. Assert price levels are reasonable
    assert (cash_df["close"] > 5000).all()
    assert (cash_df["close"] < 50000).all()
    assert (vix_df["close"] > 5.0).all()
    assert (vix_df["close"] < 100.0).all()

