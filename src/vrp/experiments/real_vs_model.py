"""Rebuild mode-isolated reports and matched NSE versus Black-Scholes results."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from vrp.experiments.new_filters import run_experiments
from vrp.experiments.p2_diagnostics import run_p2_diagnostics
from vrp.pipeline import run_full_pipeline


ROOT = Path(__file__).resolve().parents[3]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _trade_summary(path: Path, mode: str) -> pd.DataFrame:
    trades = pd.read_csv(path, parse_dates=["entry_date", "expiry_date"])
    if "data_mode" in trades and set(trades["data_mode"].dropna().astype(str)) - {mode}:
        raise ValueError(f"Trade input {path} does not match requested mode {mode}.")
    return trades


def _write_matched_comparison(real_dir: Path, model_dir: Path) -> pd.DataFrame:
    strategies = {
        "always_sell": "Always sell",
        "filtered": "Frozen filtered",
        "vix_scaled": "VIX scaled",
    }
    matched_frames = []
    summary_rows = []
    for rule, label in strategies.items():
        real = _trade_summary(real_dir / f"trades_{rule}.csv", "real_options")
        model = _trade_summary(model_dir / f"trades_{rule}.csv", "simulated_bs")
        real = real[["cycle_id", "entry_date", "expiry_date", "skipped", "net_pnl", "gross_pnl", "lot_size"]]
        model = model[["cycle_id", "entry_date", "expiry_date", "skipped", "net_pnl", "gross_pnl", "lot_size"]]
        paired = real.merge(model, on="cycle_id", suffixes=("_real", "_bs"), validate="one_to_one")
        if paired.empty:
            raise ValueError(f"No matched cycles for {rule} between real and simulated modes.")
        paired.insert(1, "strategy", label)
        paired["net_pnl_difference_real_minus_bs"] = paired["net_pnl_real"] - paired["net_pnl_bs"]
        matched_frames.append(paired)
        summary_rows.append({
            "strategy": label,
            "matched_cycles": len(paired),
            "real_executed": int((~paired["skipped_real"].astype(bool)).sum()),
            "simulated_bs_executed": int((~paired["skipped_bs"].astype(bool)).sum()),
            "real_net_pnl_inr": float(paired["net_pnl_real"].sum()),
            "simulated_bs_net_pnl_inr": float(paired["net_pnl_bs"].sum()),
            "real_minus_bs_net_pnl_inr": float(paired["net_pnl_difference_real_minus_bs"].sum()),
        })
    cycle_table = pd.concat(matched_frames, ignore_index=True)
    cycle_table.to_csv(real_dir / "real_vs_black_scholes_cycles.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(real_dir / "real_vs_black_scholes_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    for label, rows in cycle_table.groupby("strategy"):
        rows = rows.sort_values("entry_date_real")
        ax.plot(rows["entry_date_real"], rows["net_pnl_real"], marker="o", label=f"NSE: {label}")
        ax.plot(rows["entry_date_real"], rows["net_pnl_bs"], marker=".", linestyle="--", label=f"Black-Scholes: {label}")
    ax.set_title("Matched monthly net P&L: NSE settlements and Black-Scholes premiums")
    ax.set_ylabel("Net P&L (INR)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(real_dir / "real_vs_black_scholes_pnl.png", dpi=180)
    plt.close(fig)
    return summary


def run_real_comparison(root: Path = ROOT, bootstrap_reps: int = 1000, reuse_pipeline: bool = False) -> dict:
    root = root.resolve()
    reports_root = root / "reports"
    archive = root / "reports_archive_before_fixes.zip"
    frozen_summary_path = reports_root / "summary.json"
    frozen_signal_path = reports_root / "update_1" / "selected_thresholds.csv"
    if not archive.is_file():
        raise FileNotFoundError("Archive reports before running: reports_archive_before_fixes.zip is missing.")
    if not frozen_summary_path.is_file():
        raise FileNotFoundError(f"Frozen baseline summary is missing: {frozen_summary_path}")
    frozen_summary = json.loads(frozen_summary_path.read_text(encoding="utf-8"))
    frozen_thresholds = frozen_summary.get("evaluation_split", {}).get("selected_filter_thresholds")
    if not frozen_thresholds:
        raise ValueError("The archived baseline summary contains no frozen filter thresholds.")
    if not frozen_signal_path.is_file():
        raise FileNotFoundError(f"Frozen Update 1 signal thresholds are missing: {frozen_signal_path}")
    signal_frame = pd.read_csv(frozen_signal_path)
    frozen_signal_thresholds = dict(zip(signal_frame["strategy"], pd.to_numeric(signal_frame["selected_threshold"])))

    real_reports = reports_root / "real_options_24_cycles"
    model_reports = reports_root / "simulated_bs"
    if not reuse_pipeline:
        for destination in (real_reports, model_reports):
            destination = destination.resolve()
            if not destination.is_relative_to(reports_root.resolve()):
                raise ValueError(f"Refusing to replace report path outside reports/: {destination}")
            if destination.exists():
                shutil.rmtree(destination)
            destination.mkdir(parents=True)

    input_paths = [
        root / "config" / "data.yaml",
        root / "config" / "costs.yaml",
        root / "config" / "strategy.yaml",
        root / "data" / "raw" / "vix_daily.csv",
        root / "data" / "raw" / "nifty50_daily.csv",
        *sorted((root / "data" / "raw" / "bhavcopy").rglob("*.zip")),
        archive,
        frozen_summary_path,
        frozen_signal_path,
    ]
    missing = [str(path) for path in input_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required inputs are missing: " + ", ".join(missing))

    mode_paths = {
        "real_options": (root / "data" / "processed" / "real_options", real_reports),
        "simulated_bs": (root / "data" / "processed" / "simulated_bs", model_reports),
    }
    experiment_results = {}
    for mode, (processed, reports) in mode_paths.items():
        if reuse_pipeline:
            if not (processed / "options.parquet").is_file() or not (reports / "summary.json").is_file():
                raise FileNotFoundError(f"Cannot resume {mode}; processed data or pipeline summary is missing.")
        else:
            run_full_pipeline(
                config_dir=root / "config",
                reports_dir=reports,
                processed_dir=processed,
                data_mode_override=mode,
                frozen_filter_params=frozen_thresholds,
                options_start_date=("2024-11-01" if mode == "simulated_bs" else None),
                expiry_start_date="2024-12-01",
                fixed_window_report=True,
            )
        experiment_results[mode] = run_experiments(
            root,
            mode,
            bootstrap_reps=bootstrap_reps,
            processed_dir=processed,
            reports_dir=reports,
            frozen_thresholds=frozen_thresholds,
            frozen_signal_thresholds=frozen_signal_thresholds,
        )

    comparison = _write_matched_comparison(real_reports, model_reports)
    run_p2_diagnostics(real_reports, root / "data" / "processed" / "real_options")
    shutil.copy2(real_reports / "strategy_comparison.csv", real_reports / "comparison.csv")
    update_dir = real_reports / "update_1"
    shutil.copy2(update_dir / "heldout_comparison.csv", real_reports / "update1_filters_comparison.csv")
    update_trade_frames = []
    for path in sorted(update_dir.glob("trades_*.csv")):
        frame = pd.read_csv(path)
        frame["update1_trade_source"] = path.stem.removeprefix("trades_")
        update_trade_frames.append(frame)
    pd.concat(update_trade_frames, ignore_index=True).to_csv(
        real_reports / "update1_filters_trades.csv", index=False
    )
    update_summary = {
        "data_mode": "real_options",
        "data_mode_label": "REAL NSE OPTIONS + REAL VIX/NIFTY",
        "signal_evaluation_note": experiment_results["real_options"]["metadata"]["signal_evaluation_note"],
        "threshold_selection": experiment_results["real_options"]["metadata"]["threshold_selection"],
        "metrics": experiment_results["real_options"]["metrics"].query("sample == 'held_out'").to_dict(orient="records"),
        "tests": experiment_results["real_options"]["tests"].to_dict(orient="records"),
    }
    (real_reports / "update1_filters_summary.json").write_text(
        json.dumps(update_summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    # Preserve the established single-strategy alias while the named strategy
    # logs remain authoritative and mode-stamped.
    shutil.copy2(real_reports / "trades_always_sell.csv", real_reports / "trades.csv")
    manifest = {
        "data_modes": ["real_options", "simulated_bs"],
        "frozen_filter_thresholds": frozen_thresholds,
        "frozen_signal_thresholds": frozen_signal_thresholds,
        "matched_cycle_count": int(comparison["matched_cycles"].min()),
        "config_sha256": {
            str(path.relative_to(root)): _sha256(path)
            for path in input_paths if path.name.endswith(".yaml")
        },
        "input_sha256": {
            str(path.relative_to(root)): _sha256(path)
            for path in input_paths if path.name.endswith(".csv") or path.suffix == ".zip"
        },
        "output_sha256": {},
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip(),
    }
    for mode, (_, reports) in mode_paths.items():
        for path in sorted(reports.rglob("*")):
            if path.is_file() and path.name != "manifest.json":
                manifest["output_sha256"][str(path.relative_to(root))] = _sha256(path)
    for mode, (processed, _) in mode_paths.items():
        for path in sorted(processed.rglob("*")):
            if path.is_file():
                manifest["output_sha256"][str(path.relative_to(root))] = _sha256(path)
    manifest_path = real_reports / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"real_reports": real_reports, "model_reports": model_reports, "manifest": manifest_path, "comparison": comparison}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--reuse-pipeline", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_reps < 100:
        parser.error("--bootstrap-reps must be at least 100")
    result = run_real_comparison(args.root, args.bootstrap_reps, args.reuse_pipeline)
    print(f"Real reports: {result['real_reports']}")
    print(f"Mode comparison manifest: {result['manifest']}")


if __name__ == "__main__":
    main()
