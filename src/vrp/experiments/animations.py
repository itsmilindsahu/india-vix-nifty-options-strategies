"""Create explanatory GIFs from the saved Core 1 held-out backtest results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch

CAPITAL_INR = 5_000_000.0
HELDOUT_MONTHS = 24
ANIMATION_FPS = 4
SIMULATION_NOTE = "Historical Nifty/VIX; Black-Scholes simulated premiums, not NSE option prices"

TRADE_SERIES = {
    "Always-sell": "trades_core_1_always_sell.csv",
    "VIX scaled": "trades_core_1_original_vix_scaled.csv",
    "5d VIX momentum": "trades_new_vix_momentum_5d.csv",
    "VIX–Nifty divergence": "trades_new_vix_nifty_divergence.csv",
    "Combined Ridge": "trades_new_combined_ridge.csv",
}


def _read_heldout_trades(directory: Path) -> tuple[list[str], pd.DataFrame]:
    baseline_path = directory / TRADE_SERIES["Always-sell"]
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Required held-out trade data is missing: {baseline_path}")
    baseline = pd.read_csv(baseline_path, parse_dates=["entry_date", "expiry_date"])
    baseline = baseline.sort_values("entry_date").reset_index(drop=True)
    if len(baseline) < HELDOUT_MONTHS:
        raise ValueError(f"Expected at least {HELDOUT_MONTHS} trade cycles in {baseline_path}")
    heldout_ids = baseline.tail(HELDOUT_MONTHS)["cycle_id"].astype(str).tolist()
    series = {}
    for label, filename in TRADE_SERIES.items():
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required held-out trade data is missing: {path}")
        frame = pd.read_csv(path, parse_dates=["entry_date"])
        frame["cycle_id"] = frame["cycle_id"].astype(str)
        frame = frame.set_index("cycle_id").reindex(heldout_ids)
        series[label] = frame
    dates = baseline.tail(HELDOUT_MONTHS).set_index("cycle_id").reindex(heldout_ids)["entry_date"]
    pnl = pd.DataFrame(
        {
            label: pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
            for label, frame in series.items()
        },
        index=heldout_ids,
    )
    pnl.index.name = "cycle_id"
    return heldout_ids, pd.DataFrame(
        {
            "entry_date": pd.to_datetime(dates).to_numpy(),
            **{name: pnl[name].to_numpy(dtype=float) for name in pnl.columns},
        },
        index=heldout_ids,
    ).assign(
        **{
            f"{name}_signal": pd.to_numeric(
                series[name]["signal_score"], errors="coerce"
            ).to_numpy()
            for name in ("VIX–Nifty divergence",)
        },
        **{
            f"{name}_threshold": pd.to_numeric(
                series[name]["selected_threshold"], errors="coerce"
            ).to_numpy()
            for name in ("VIX–Nifty divergence",)
        },
        **{
            f"{name}_skipped": series[name]["skipped"].fillna(True).astype(bool).to_numpy()
            for name in ("VIX–Nifty divergence",)
        },
    )


def _save_equity_animation(data: pd.DataFrame, destination: Path) -> None:
    colors = {
        "Always-sell": "#1f77b4",
        "5d VIX momentum": "#2ca02c",
        "VIX–Nifty divergence": "#ff7f0e",
        "Combined Ridge": "#9467bd",
        "VIX scaled": "#d62728",
    }
    dates = pd.to_datetime(data["entry_date"])
    fig, (equity_ax, drawdown_ax) = plt.subplots(
        2, 1, figsize=(9.2, 6.0), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    lines = {}
    equity_values = []
    drawdown_values = []
    for name in TRADE_SERIES:
        pnl = pd.to_numeric(data[name], errors="coerce").fillna(0.0).to_numpy()
        returns = pnl / CAPITAL_INR
        equity = np.cumprod(1.0 + returns)
        drawdown = (equity / np.maximum.accumulate(equity) - 1.0) * 100.0
        (equity_line,) = equity_ax.plot([], [], lw=2, color=colors[name], label=name)
        (drawdown_line,) = drawdown_ax.plot([], [], lw=1.6, color=colors[name], label=name)
        lines[name] = (equity_line, drawdown_line, equity, drawdown)
        equity_values.extend(equity.tolist())
        drawdown_values.extend(drawdown.tolist())

    equity_ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    equity_ax.set_xlim(dates.iloc[0] - pd.Timedelta(days=12), dates.iloc[-1] + pd.Timedelta(days=12))
    equity_ax.set_ylim(min(0.99, min(equity_values) - 0.01), max(1.01, max(equity_values) + 0.02))
    equity_ax.set_ylabel("Growth of fixed capital")
    equity_ax.set_title("Held-out equity and drawdown — cycle-by-cycle")
    equity_ax.legend(loc="upper left", ncol=2, fontsize=8)
    drawdown_ax.set_ylabel("Drawdown (%)")
    drawdown_ax.set_ylim(min(-0.5, min(drawdown_values) - 0.5), 0.5)
    drawdown_ax.set_xlabel("Monthly entry date")
    drawdown_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    drawdown_ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    for axis in (equity_ax, drawdown_ax):
        axis.grid(alpha=0.25)
    note = fig.text(0.5, 0.01, SIMULATION_NOTE, ha="center", fontsize=8, color="#555555")
    progress = fig.suptitle("Starting held-out replay", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))

    def update(frame: int):
        end = frame + 1
        for name, (equity_line, drawdown_line, equity, drawdown) in lines.items():
            equity_line.set_data(dates.iloc[:end], equity[:end])
            drawdown_line.set_data(dates.iloc[:end], drawdown[:end])
        progress.set_text(
            f"Held-out replay through {dates.iloc[frame]:%b %Y} ({end}/{len(dates)} cycles)"
        )
        return [
            artist
            for group in lines.values()
            for artist in group[:2]
        ] + [progress, note]

    animation = FuncAnimation(
        fig, update, frames=len(data), interval=1000 // ANIMATION_FPS, blit=False
    )
    animation.save(destination, writer=PillowWriter(fps=ANIMATION_FPS), dpi=85)
    plt.close(fig)


def _save_filter_animation(data: pd.DataFrame, destination: Path) -> None:
    dates = pd.to_datetime(data["entry_date"])
    scores = pd.to_numeric(data["VIX–Nifty divergence_signal"], errors="coerce").to_numpy()
    thresholds = pd.to_numeric(data["VIX–Nifty divergence_threshold"], errors="coerce")
    if thresholds.isna().all():
        raise ValueError("Held-out divergence thresholds are missing; cannot explain filter decisions.")
    threshold = float(thresholds.dropna().iloc[0])
    skipped = data["VIX–Nifty divergence_skipped"].astype(bool).to_numpy()
    pnl = pd.to_numeric(data["VIX–Nifty divergence"], errors="coerce").fillna(0.0).to_numpy()
    valid = np.isfinite(scores)
    low_score = float(np.nanmin(scores[valid])) if valid.any() else threshold - 1.0
    high_score = float(np.nanmax(scores[valid])) if valid.any() else threshold + 1.0
    padding = max((high_score - low_score) * 0.12, 0.1)

    fig, (signal_ax, pnl_ax) = plt.subplots(
        2, 1, figsize=(9.2, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]}
    )
    signal_ax.axhline(threshold, color="#d62728", ls="--", lw=1.6, label="Development-selected cutoff")
    signal_ax.set_ylim(low_score - padding, high_score + padding)
    signal_ax.set_ylabel("Favourable signal score")
    signal_ax.set_title("VIX–Nifty divergence: score at entry → take or skip")
    signal_ax.grid(alpha=0.25)
    signal_ax.legend(loc="upper left", fontsize=8)
    (signal_line,) = signal_ax.plot([], [], color="#4c78a8", alpha=0.55, lw=1.2)
    entered_points = signal_ax.scatter([], [], color="#2ca02c", s=38, label="Trade taken", zorder=3)
    skipped_points = signal_ax.scatter([], [], color="#9e9e9e", s=38, label="Skipped", zorder=3)

    pnl_ax.axhline(0.0, color="gray", lw=0.8)
    pnl_ax.set_ylabel("Net P&L (INR)")
    pnl_ax.set_xlabel("Entry date (P&L realized at expiry)")
    pnl_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    pnl_ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    pnl_ax.grid(axis="y", alpha=0.25)
    scale = max(float(np.max(np.abs(pnl))), 1.0) * 1.15
    pnl_ax.set_ylim(-scale, scale)
    bars = pnl_ax.bar(dates, np.zeros(len(data)), width=18, color="#4c78a8", alpha=0.8)
    title = fig.suptitle("Historical entry-decision replay", fontsize=12, fontweight="bold")
    fig.text(
        0.5,
        0.01,
        "Green = filter passes. Grey = skipped. Bars show expiry P&L, not a live forecast. " + SIMULATION_NOTE,
        ha="center",
        fontsize=7.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))

    def update(frame: int):
        end = frame + 1
        signal_line.set_data(dates.iloc[:end], scores[:end])
        taken = np.arange(end)[(~skipped[:end]) & valid[:end]]
        not_taken = np.arange(end)[skipped[:end] & valid[:end]]
        entered_points.set_offsets(
            np.column_stack((mdates.date2num(dates.iloc[taken]), scores[taken]))
            if len(taken)
            else np.empty((0, 2))
        )
        skipped_points.set_offsets(
            np.column_stack((mdates.date2num(dates.iloc[not_taken]), scores[not_taken]))
            if len(not_taken)
            else np.empty((0, 2))
        )
        for index, bar in enumerate(bars):
            height = pnl[index] if index < end else 0.0
            bar.set_height(height)
            bar.set_color("#2ca02c" if height >= 0 else "#d62728")
        title.set_text(
            f"VIX–Nifty divergence | through {dates.iloc[frame]:%b %Y} ({end}/{len(dates)} cycles)"
        )
        return [signal_line, entered_points, skipped_points, title, *bars]

    animation = FuncAnimation(
        fig, update, frames=len(data), interval=1000 // ANIMATION_FPS, blit=False
    )
    animation.save(destination, writer=PillowWriter(fps=ANIMATION_FPS), dpi=85)
    plt.close(fig)


def _save_risk_return_animation(report_path: Path, destination: Path) -> None:
    table = pd.read_csv(report_path)
    table = table[table["sample"] == "held_out"].copy()
    if table.empty:
        raise ValueError(f"No held-out strategy rows found in {report_path}")
    x = pd.to_numeric(table["annualized_vol_pct"], errors="coerce").to_numpy()
    y = pd.to_numeric(table["annualized_return_pct"], errors="coerce").to_numpy()
    sharpe = pd.to_numeric(table["sharpe_ratio"], errors="coerce").fillna(0.0).to_numpy()
    drawdown = pd.to_numeric(table["max_drawdown_pct"], errors="coerce").abs().to_numpy()
    labels = table["strategy"].astype(str).tolist()
    labels = [label.replace("Core 1: ", "").replace("New: ", "") for label in labels]
    sizes = 60.0 + np.clip(drawdown, 0.0, 40.0) * 5.0
    key_y = np.linspace(0.9, 0.06, len(labels))

    fig, (ax, key_ax) = plt.subplots(
        1,
        2,
        figsize=(11.4, 6.2),
        gridspec_kw={"width_ratios": [3.4, 1.5]},
    )
    ax.axhline(0.0, color="#555555", lw=0.9)
    ax.axvline(5.0, color="#777777", lw=1.0, ls="--", label="5% vol reference")
    ax.grid(alpha=0.25)
    ax.set_xlabel("Annualized volatility (%) — lower is less variable")
    ax.set_ylabel("Annualized net return (%)")
    ax.set_title("Held-out risk / return comparison | marker size reflects drawdown")
    ax.text(
        0.01,
        0.01,
        "Color = Sharpe (red lower, green higher). " + SIMULATION_NOTE,
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
    )
    ax.set_xlim(min(0.0, float(np.nanmin(x)) - 2), float(np.nanmax(x)) * 1.12 + 1)
    ax.set_ylim(min(-3.0, float(np.nanmin(y)) - 1), max(11.0, float(np.nanmax(y)) * 1.15 + 1))
    points = ax.scatter([], [], c=[], cmap="RdYlGn", vmin=-2.0, vmax=1.0, s=[])
    colorbar = fig.colorbar(points, ax=ax)
    colorbar.set_label("Annualized Sharpe ratio")
    number_offsets = [
        (11, 12),
        (8, -11),
        (-12, -10),
        (-12, 9),
        (11, 8),
        (-14, -14),
        (10, -9),
        (-12, 8),
        (10, 10),
        (-12, -10),
        (10, -10),
        (10, 10),
        (-13, 8),
        (8, -10),
    ]
    number_labels = [
        ax.annotate(
            str(index + 1),
            (x[index], y[index]),
            xytext=number_offsets[index],
            textcoords="offset points",
            fontsize=6.5,
            fontweight="bold",
            bbox={"boxstyle": "circle,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85},
            visible=False,
        )
        for index, label in enumerate(labels)
    ]
    key_ax.axis("off")
    key_ax.text(
        0.02,
        0.98,
        "Point key (numbers on chart)",
        transform=key_ax.transAxes,
        fontsize=8,
        fontweight="bold",
        va="top",
    )
    key_labels = [
        key_ax.text(
            0.02,
            key_y[index],
            f"{index + 1}. {label}",
            transform=key_ax.transAxes,
            fontsize=7.2,
            va="center",
            visible=False,
        )
        for index, label in enumerate(labels)
    ]
    title = fig.suptitle("Revealing held-out strategies", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    def update(frame: int):
        end = frame + 1
        points.set_offsets(np.column_stack((x[:end], y[:end])))
        points.set_array(sharpe[:end])
        points.set_sizes(sizes[:end])
        for index, label in enumerate(number_labels):
            label.set_visible(index < end)
        for index, label in enumerate(key_labels):
            label.set_visible(index < end)
        title.set_text(
            f"Held-out risk / return | {end}/{len(table)} strategies revealed"
        )
        return [points, title, *number_labels, *key_labels]

    animation = FuncAnimation(
        fig, update, frames=len(table), interval=1000 // ANIMATION_FPS, blit=False
    )
    animation.save(destination, writer=PillowWriter(fps=ANIMATION_FPS), dpi=85)
    plt.close(fig)


def _save_lifecycle_animation(destination: Path) -> None:
    steps = [
        ("1  Market data", "Nifty close + India VIX\nobserved through entry date"),
        ("2  Build signals", "VRP, spread, momentum,\ndownside risk, divergence"),
        ("3  Apply entry filter", "Development threshold only;\nno held-out tuning"),
        ("4  Enter monthly trade", "Short ATM Nifty call + put;\noriginal lots and costs"),
        ("5  Hold to expiry", "Monthly expiry framework;\nsettle at expiry"),
        ("6  Measure net result", "Subtract modeled costs;\nreturns on INR 50 lakh"),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 4.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = []
    centers = np.linspace(0.09, 0.91, len(steps))
    box_width = 0.14
    for index, ((heading, detail), center) in enumerate(zip(steps, centers)):
        box = FancyBboxPatch(
            (center - box_width / 2, 0.34),
            box_width,
            0.38,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor="#e8eef5",
            edgecolor="#486581",
            linewidth=1.3,
            alpha=0.35,
        )
        ax.add_patch(box)
        ax.text(center, 0.61, heading, ha="center", va="center", fontsize=9, fontweight="bold", wrap=True)
        ax.text(center, 0.45, detail, ha="center", va="center", fontsize=7.3, wrap=True)
        boxes.append(box)
        if index < len(steps) - 1:
            ax.annotate(
                "",
                xy=(centers[index + 1] - box_width / 2 - 0.005, 0.53),
                xytext=(center + box_width / 2 + 0.005, 0.53),
                arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#486581"},
            )
    heading = ax.text(
        0.5, 0.91, "How the monthly VRP backtest works", ha="center", va="center",
        fontsize=14, fontweight="bold",
    )
    progress = ax.text(0.5, 0.19, "", ha="center", va="center", fontsize=10, color="#334e68")
    caveat = ax.text(0.5, 0.07, SIMULATION_NOTE, ha="center", va="center", fontsize=8, color="#555555")
    fig.tight_layout()

    def update(frame: int):
        for index, box in enumerate(boxes):
            active = index == frame
            completed = index < frame
            box.set_alpha(1.0 if active else (0.65 if completed else 0.35))
            box.set_facecolor("#b7e4c7" if active else ("#dbe7f3" if completed else "#e8eef5"))
        progress.set_text(f"Step {frame + 1} of {len(steps)}: {steps[frame][0].split('  ', 1)[1]}")
        return [*boxes, heading, progress, caveat]

    animation = FuncAnimation(
        fig, update, frames=len(steps), interval=850, blit=False, repeat=True
    )
    animation.save(destination, writer=PillowWriter(fps=2), dpi=95)
    plt.close(fig)


def generate_animations(project_root: str | Path, reports_dir: str | Path | None = None) -> list[Path]:
    """Render four historical explanatory GIFs from completed experiment outputs."""
    root = Path(project_root).resolve()
    output = Path(reports_dir).resolve() / "update_1" if reports_dir else root / "reports" / "update_1"
    gif_dir = output / "gifs"
    gif_dir.mkdir(parents=True, exist_ok=True)
    _, heldout = _read_heldout_trades(output)
    paths = [
        gif_dir / "strategy_lifecycle.gif",
        gif_dir / "heldout_equity.gif",
        gif_dir / "divergence_filter_decisions.gif",
        gif_dir / "heldout_risk_return.gif",
    ]
    _save_lifecycle_animation(paths[0])
    _save_equity_animation(heldout, paths[1])
    _save_filter_animation(heldout, paths[2])
    _save_risk_return_animation(output / "heldout_comparison.csv", paths[3])
    return paths
