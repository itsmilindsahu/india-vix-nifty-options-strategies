"""Tests for data loaders, bhavcopy parsing (legacy & UDiFF), and validation rules."""

import io
import pytest
import pandas as pd
import numpy as np

from vrp.data.download import download_bhavcopy_date

from vrp.data.bhavcopy import (
    CANONICAL_COLUMNS,
    detect_bhavcopy_format,
    parse_legacy_bhavcopy,
    parse_udiff_bhavcopy,
)
from vrp.data.validate import (
    DataValidationError,
    drop_incomplete_latest_bar,
    validate_cash_series,
    validate_options_bhavcopy,
    validate_vix_series,
)


def test_drop_incomplete_latest_bar():
    frame = pd.DataFrame({
        "date": ["2026-11-30", "2026-12-01"],
        "open": [100.0, 100.0],
        "high": [101.0, 101.0],
        "low": [99.0, 99.0],
        "close": [100.5, 100.5],
    })
    frame.loc[1, "high"] = np.nan

    cleaned = drop_incomplete_latest_bar(frame)

    assert cleaned["date"].iloc[-1] == pd.Timestamp("2026-11-30")


def test_bhavcopy_download_creates_sha_manifest(tmp_path, monkeypatch):
    class FakeResponse:
        status_code = 200
        content = b"archive-fixture"

    monkeypatch.setattr("vrp.data.download.requests.get", lambda *args, **kwargs: FakeResponse())

    path = download_bhavcopy_date("2025-01-28", tmp_path)

    assert path is not None
    assert path.exists()
    manifest = tmp_path / "bhavcopy" / "MANIFEST.csv"
    assert manifest.exists()
    manifest_text = manifest.read_text(encoding="utf-8")
    assert "sha256" in manifest_text


def test_detect_bhavcopy_format():
    legacy_cols = ["INSTRUMENT", "SYMBOL", "EXPIRY_DT", "STRIKE_PR", "OPTION_TYP", "CLOSE", "SETTLE_PR", "TIMESTAMP"]
    udiff_cols = ["TradDt", "FinInstrmTp", "TradgSymb", "XpryDt", "StrkPric", "OptnTp", "ClsPric", "SttlmPric"]

    assert detect_bhavcopy_format(legacy_cols) == "legacy"
    assert detect_bhavcopy_format(udiff_cols) == "udiff"

    with pytest.raises(ValueError):
        detect_bhavcopy_format(["colA", "colB", "colC"])


def test_parse_legacy_bhavcopy():
    csv_data = """INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP
OPTIDX,NIFTY,28-May-2020,9000,CE,150.0,180.0,140.0,170.0,170.0,1500,250.0,50000,1000,25-May-2020
OPTIDX,NIFTY,28-May-2020,9000,PE,80.0,95.0,70.0,75.0,75.0,1200,200.0,40000,-500,25-May-2020
OPTIDX,BANKNIFTY,28-May-2020,18000,CE,300.0,350.0,280.0,310.0,310.0,800,150.0,20000,200,25-May-2020
"""
    raw_df = pd.read_csv(io.StringIO(csv_data))
    parsed = parse_legacy_bhavcopy(raw_df, symbol_filter="NIFTY")

    assert len(parsed) == 2
    assert list(parsed.columns) == CANONICAL_COLUMNS
    assert parsed["symbol"].iloc[0] == "NIFTY"
    assert parsed["strike"].tolist() == [9000.0, 9000.0]
    assert parsed["option_type"].tolist() == ["CE", "PE"]
    assert parsed["settle_price"].tolist() == [170.0, 75.0]


def test_parse_udiff_bhavcopy():
    csv_data = """TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TradgSymb,SctySrs,XpryDt,StrkPric,OptnTp,FininstrmActlVal,OpnPric,HghPric,LwPric,ClsPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal
2024-08-01,2024-08-01,FO,NSE,OPTIDX,12345,INF000000001,NIFTY24AUG24500CE,XX,2024-08-29,24500.0,CE,24500.0,210.0,230.0,195.0,205.0,205.0,45000,1200,2500,500.0
2024-08-01,2024-08-01,FO,NSE,OPTIDX,12346,INF000000002,NIFTY24AUG24500PE,XX,2024-08-29,24500.0,PE,24500.0,180.0,195.0,165.0,175.0,175.0,42000,800,2100,450.0
"""
    raw_df = pd.read_csv(io.StringIO(csv_data))
    parsed = parse_udiff_bhavcopy(raw_df, symbol_filter="NIFTY")

    assert len(parsed) == 2
    assert list(parsed.columns) == CANONICAL_COLUMNS
    assert parsed["symbol"].iloc[0] == "NIFTY"
    assert parsed["strike"].tolist() == [24500.0, 24500.0]
    assert parsed["option_type"].tolist() == ["CE", "PE"]
    assert parsed["settle_price"].tolist() == [205.0, 175.0]


def test_parse_current_udiff_bhavcopy_filters_exact_nifty_index_options():
    csv_data = """TradDt,FinInstrmTp,ISIN,TckrSymb,XpryDt,StrkPric,OptnTp,OpnPric,HghPric,LwPric,ClsPric,SttlmPric,OpnIntrst,TtlTradgVol,UndrlygPric
2026-11-23,IDO,,NIFTY,2026-11-23,26000,CE,250,300,200,275,275,1000,250,26000
2026-11-23,IDO,,BANKNIFTY,2026-11-23,53000,CE,600,700,500,650,650,2000,500,53000
2026-11-23,IDO,,NIFTYNXT50,2026-11-23,80000,PE,400,450,350,375,375,1500,300,80000
2026-11-23,IDF,,NIFTY,2026-11-23,0,XX,25000,26000,24900,25900,25900,5000,100,25900
"""
    raw_df = pd.read_csv(io.StringIO(csv_data))
    parsed = parse_udiff_bhavcopy(raw_df, symbol_filter="NIFTY")

    assert len(parsed) == 1
    assert parsed.loc[0, "symbol"] == "NIFTY"
    assert parsed.loc[0, "instrument"] == "OPTIDX"
    assert parsed.loc[0, "option_type"] == "CE"
    assert parsed.loc[0, "settle_price"] == 275.0
    assert parsed.loc[0, "contracts"] == 250

    futures = parse_udiff_bhavcopy(raw_df, symbol_filter="NIFTY", instrument_filter="FUTIDX")
    assert len(futures) == 1
    assert futures["instrument"].iloc[0] == "FUTIDX"
    assert futures["expiry"].iloc[0] == pd.Timestamp("2026-11-23")


def test_validate_vix_bounds_and_dups():
    good_vix = pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=5, freq="D"),
        "close": [14.5, 15.0, 14.8, 16.2, 15.5],
    })
    # Should pass without error
    validate_vix_series(good_vix)

    # Duplicate dates
    dup_vix = pd.DataFrame({
        "date": [pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-01")],
        "close": [15.0, 15.2],
    })
    with pytest.raises(DataValidationError, match="Duplicate dates"):
        validate_vix_series(dup_vix)

    # Implausible VIX (negative or > 120)
    crazy_vix = pd.DataFrame({
        "date": [pd.Timestamp("2023-01-01")],
        "close": [-1.0],
    })
    with pytest.raises(DataValidationError, match="plausible range"):
        validate_vix_series(crazy_vix)


def test_validate_options_duplicate_keys_and_negatives():
    bad_options = pd.DataFrame({
        "date": [pd.Timestamp("2023-01-05"), pd.Timestamp("2023-01-05")],
        "expiry": [pd.Timestamp("2023-01-26"), pd.Timestamp("2023-01-26")],
        "strike": [18000.0, 18000.0],
        "option_type": ["CE", "CE"],  # Duplicate!
        "settle_price": [120.0, 122.0],
    })
    with pytest.raises(DataValidationError, match="duplicate option records"):
        validate_options_bhavcopy(bad_options)

    neg_price_options = pd.DataFrame({
        "date": [pd.Timestamp("2023-01-05")],
        "expiry": [pd.Timestamp("2023-01-26")],
        "strike": [18000.0],
        "option_type": ["CE"],
        "settle_price": [-15.0],  # Negative!
    })
    with pytest.raises(DataValidationError, match="Negative values"):
        validate_options_bhavcopy(neg_price_options)

