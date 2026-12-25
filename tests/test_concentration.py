"""Tests for leave-one-cycle-out and leave-two-out concentration diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vrp.stats.concentration import compute_concentration_tables


def test_concentration_leave_one_and_two_out():
    cycles = ["2025-01", "2025-02", "2025-03", "2025-04"]
    baseline = pd.DataFrame({"cycle_id": cycles, "net_pnl": [0.0, 0.0, -200.0, -300.0]})
    # Excess vs baseline: [+10, -5, +200, +300]; total = +505
    cand = pd.DataFrame({"cycle_id": cycles, "net_pnl": [10.0, -5.0, 0.0, 0.0]})

    summary, loo = compute_concentration_tables({"Divergence": cand}, baseline, cycles)
    assert len(summary) == 1
    assert len(loo) == 4
    row = summary.iloc[0]
    assert np.isclose(row["total_excess_inr"], 505.0)
    assert row["top1_cycle"] == "2025-04"
    assert np.isclose(row["top1_excess_inr"], 300.0)
    assert np.isclose(row["leave_one_out_min_remaining_inr"], 205.0)
    assert row["top2_cycles"] == "2025-03, 2025-04"
    assert np.isclose(row["top2_excess_inr"], 500.0)
    assert np.isclose(row["leave_two_out_min_remaining_inr"], 5.0)
