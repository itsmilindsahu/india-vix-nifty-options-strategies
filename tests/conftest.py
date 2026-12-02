"""Pytest fixtures for VRP test suite."""

import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

# Ensure src is on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vrp.data.synthetic import generate_synthetic_market_data


@pytest.fixture(scope="session")
def synthetic_dataset():
    """Generate a lightweight 2-year synthetic dataset for testing."""
    cash_df, vix_df, options_df = generate_synthetic_market_data(
        start_date="2022-01-01",
        end_date="2023-12-31",
        seed=123,
        num_strikes_each_side=5,
    )
    return {
        "cash": cash_df,
        "vix": vix_df,
        "options": options_df,
    }


@pytest.fixture
def config_data_path():
    """Path to config/data.yaml."""
    return Path(__file__).resolve().parent.parent / "config" / "data.yaml"


@pytest.fixture
def config_costs_path():
    """Path to config/costs.yaml."""
    return Path(__file__).resolve().parent.parent / "config" / "costs.yaml"


@pytest.fixture
def config_strategy_path():
    """Path to config/strategy.yaml."""
    return Path(__file__).resolve().parent.parent / "config" / "strategy.yaml"

