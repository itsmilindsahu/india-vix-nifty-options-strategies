import numpy as np
import pandas as pd
from PIL import Image

from vrp.experiments.animations import TRADE_SERIES, generate_animations


def test_generate_animations_creates_readable_multiframe_gifs(tmp_path):
    output = tmp_path / "reports" / "update_1"
    output.mkdir(parents=True)
    dates = pd.date_range("2024-01-01", periods=30, freq="MS")
    cycle_ids = dates.strftime("%Y-%m")
    rng = np.random.default_rng(42)

    for label, filename in TRADE_SERIES.items():
        frame = pd.DataFrame(
            {
                "cycle_id": cycle_ids,
                "entry_date": dates,
                "expiry_date": dates + pd.Timedelta(days=25),
                "net_pnl": rng.normal(10_000, 30_000, len(dates)),
                "skipped": [False] * len(dates),
                "signal_score": np.linspace(-1.5, 1.0, len(dates)),
                "selected_threshold": [-0.5] * len(dates),
            }
        )
        if label == "VIX–Nifty divergence":
            frame["skipped"] = frame["signal_score"] < frame["selected_threshold"]
        frame.to_csv(output / filename, index=False)

    strategies = [
        "Core 1: always-sell",
        "Core 1: original VIX-scaled",
        "New: VIX momentum 5d",
        "New: VIX-Nifty divergence",
        "New: combined Ridge",
    ]
    pd.DataFrame(
        {
            "strategy": strategies,
            "sample": ["held_out"] * len(strategies),
            "annualized_vol_pct": [7.0, 30.0, 4.0, 4.5, 7.5],
            "annualized_return_pct": [3.0, 8.0, 6.0, 7.5, 2.5],
            "sharpe_ratio": [-0.5, 0.2, 0.0, 0.3, -0.5],
            "max_drawdown_pct": [-6.0, -30.0, -3.0, -2.5, -5.0],
        }
    ).to_csv(output / "heldout_comparison.csv", index=False)

    paths = generate_animations(tmp_path)

    assert len(paths) == 4
    for path in paths:
        assert path.is_file()
        with Image.open(path) as image:
            assert image.format == "GIF"
            assert image.n_frames > 1
