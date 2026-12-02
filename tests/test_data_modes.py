import pandas as pd

from vrp.data.download import _normalize_yfinance_frame
from vrp.data.modes import get_data_mode_label
from vrp.data.simulated_options import _monthly_expiry_dates, generate_simulated_option_chain
from vrp.reports.figures import plot_vrp_distribution
from vrp.reports.tables import save_tables_to_disk


def test_yfinance_multiindex_data_normalizes_to_loader_columns():
    index = pd.to_datetime(["2024-01-02", "2024-01-03"])
    columns = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close"], ["^NSEI"]]
    )
    frame = pd.DataFrame([[1, 2, 0.5, 1.5], [2, 3, 1.5, 2.5]], index=index, columns=columns)

    normalized = _normalize_yfinance_frame(frame, "^NSEI")

    assert list(normalized.columns) == ["Date", "Open", "High", "Low", "Close"]
    assert normalized["Date"].tolist() == ["2024-01-02", "2024-01-03"]
    assert normalized["Close"].tolist() == [1.5, 2.5]


def test_simulated_chain_is_marked_and_uses_entry_date_quotes():
    dates = pd.bdate_range("2024-01-01", "2024-04-30")
    cash = pd.DataFrame({"date": dates, "close": 20000.0})
    vix = pd.DataFrame({"date": dates, "close": 15.0})

    chain = generate_simulated_option_chain(cash, vix, strikes_each_side=4)

    assert not chain.empty
    assert set(chain["premium_mode"]) == {"simulated_bs"}
    assert set(chain["is_synthetic"]) == {False}
    assert (chain["date"] < chain["expiry"]).all()
    assert (chain["settle_price"] >= 0).all()


def test_simulated_expiry_generation_omits_incomplete_current_month():
    dates = pd.bdate_range("2024-01-01", "2024-04-15")

    expiries = _monthly_expiry_dates(dates)

    assert [date.strftime("%Y-%m-%d") for date in expiries] == [
        "2024-01-25",
        "2024-02-29",
        "2024-03-28",
    ]


def test_supported_data_modes_have_unambiguous_labels():
    assert get_data_mode_label("simulated_bs") == "SIMULATED PREMIUMS - not NSE prices"


def test_report_outputs_include_exact_mode_and_simulated_premium_warning(tmp_path):
    table_path = tmp_path / "strategy_comparison.csv"
    save_tables_to_disk(
        {"strategy_comparison": pd.DataFrame({"Sharpe": [0.1]})},
        output_dir=tmp_path,
        data_mode="simulated_bs",
    )
    saved = pd.read_csv(table_path)

    assert saved.loc[0, "Data Mode"] == (
        "simulated_bs: SIMULATED PREMIUMS - not NSE prices"
    )

    figure = plot_vrp_distribution(
        pd.DataFrame({"vrp": [0.01, 0.02]}),
        data_mode="simulated_bs",
    )
    assert "simulated_bs" in figure.axes[0].get_title()
    assert "SIMULATED PREMIUMS - not NSE prices" in figure.axes[0].get_title()
