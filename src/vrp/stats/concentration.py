"""Leave-one-cycle-out and leave-two-out concentration diagnostics."""

from __future__ import annotations

from itertools import combinations
from typing import Dict

import numpy as np
import pandas as pd


def compute_concentration_tables(
    strategies: Dict[str, pd.DataFrame],
    baseline: pd.DataFrame,
    cycle_ids: set[str] | list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute leave-one-out and leave-two-out excess P&L tables vs always-sell.

    Returns ``(summary_df, leave_one_out_df)``.
    """
    ref = baseline.copy()
    ref["cycle_id"] = ref["cycle_id"].astype(str)
    if cycle_ids is not None:
        keep = {str(c) for c in cycle_ids}
        ref = ref[ref["cycle_id"].isin(keep)]
    ref = ref.sort_values("cycle_id")[["cycle_id", "net_pnl"]].rename(
        columns={"net_pnl": "net_pnl_always"}
    )

    summary_rows: list[dict] = []
    loo_rows: list[dict] = []

    for name, frame in strategies.items():
        cand = frame.copy()
        cand["cycle_id"] = cand["cycle_id"].astype(str)
        if cycle_ids is not None:
            cand = cand[cand["cycle_id"].isin(keep)]
        joined = ref.merge(
            cand[["cycle_id", "net_pnl"]].rename(columns={"net_pnl": "net_pnl_filter"}),
            on="cycle_id",
            how="inner",
        ).sort_values("cycle_id")
        if joined.empty:
            continue

        excess = (
            pd.to_numeric(joined["net_pnl_filter"], errors="coerce").fillna(0.0)
            - pd.to_numeric(joined["net_pnl_always"], errors="coerce").fillna(0.0)
        )
        cycles = joined["cycle_id"].tolist()
        vals = excess.to_numpy(dtype=np.float64)
        total = float(vals.sum())
        n = len(vals)

        # Leave-one-cycle-out
        loo_remaining = total - vals
        for cid, contrib, rem in zip(cycles, vals, loo_remaining):
            loo_rows.append(
                {
                    "strategy": name,
                    "dropped_cycle": cid,
                    "dropped_excess_inr": float(contrib),
                    "total_excess_inr": total,
                    "remaining_excess_inr": float(rem),
                    "share_of_total_excess": float(contrib / total) if abs(total) > 1e-9 else np.nan,
                }
            )

        top1_idx = int(np.argmax(vals))
        top1_cycle = cycles[top1_idx]
        top1_contrib = float(vals[top1_idx])
        loo_min_remaining = float(total - top1_contrib)

        # Leave-two-cycles-out: find pair whose removal leaves the smallest excess
        # (equivalently, the pair with the largest positive combined excess).
        if n >= 2:
            best_pair = None
            best_pair_sum = -np.inf
            for i, j in combinations(range(n), 2):
                pair_sum = float(vals[i] + vals[j])
                if pair_sum > best_pair_sum:
                    best_pair_sum = pair_sum
                    best_pair = (cycles[i], cycles[j])
            top2_cycles = f"{best_pair[0]}, {best_pair[1]}" if best_pair else ""
            top2_contrib = float(best_pair_sum)
            lto_min_remaining = float(total - top2_contrib)
            top2_share = float(top2_contrib / total) if abs(total) > 1e-9 else np.nan
        else:
            top2_cycles = ""
            top2_contrib = np.nan
            lto_min_remaining = np.nan
            top2_share = np.nan

        summary_rows.append(
            {
                "strategy": name,
                "n_paired_cycles": n,
                "total_excess_inr": total,
                "top1_cycle": top1_cycle,
                "top1_excess_inr": top1_contrib,
                "leave_one_out_min_remaining_inr": loo_min_remaining,
                "top1_share_of_total": float(top1_contrib / total) if abs(total) > 1e-9 else np.nan,
                "top2_cycles": top2_cycles,
                "top2_excess_inr": top2_contrib,
                "leave_two_out_min_remaining_inr": lto_min_remaining,
                "top2_share_of_total": top2_share,
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(loo_rows)
