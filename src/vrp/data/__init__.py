"""Data ingestion, normalization, calendar derivation, validation, and synthetic generator."""

from vrp.data.bhavcopy import (
    CANONICAL_COLUMNS,
    detect_bhavcopy_format,
    load_bhavcopy_file,
    parse_legacy_bhavcopy,
    parse_udiff_bhavcopy,
)
from vrp.data.calendar import ExpiryCalendar, ExpiryCycle
from vrp.data.loaders import fetch_nse_url_gracefully, load_india_vix, load_nifty_cash
from vrp.data.download import (
    download_bhavcopy_date,
    download_bhavcopy_range,
    download_market_data,
)
from vrp.data.synthetic import SYNTHETIC_LABEL, generate_synthetic_market_data
from vrp.data.validate import (
    DataValidationError,
    validate_cash_series,
    validate_options_bhavcopy,
    validate_vix_series,
)

__all__ = [
    "CANONICAL_COLUMNS",
    "detect_bhavcopy_format",
    "load_bhavcopy_file",
    "parse_legacy_bhavcopy",
    "parse_udiff_bhavcopy",
    "ExpiryCalendar",
    "ExpiryCycle",
    "load_india_vix",
    "load_nifty_cash",
    "fetch_nse_url_gracefully",
    "download_bhavcopy_date",
    "download_bhavcopy_range",
    "download_market_data",
    "generate_synthetic_market_data",
    "SYNTHETIC_LABEL",
    "DataValidationError",
    "validate_vix_series",
    "validate_cash_series",
    "validate_options_bhavcopy",
]

