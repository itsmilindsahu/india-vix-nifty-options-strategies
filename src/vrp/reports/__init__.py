"""Reporting, Visualizations, and Publication Tables."""

from vrp.reports.figures import (
    plot_drawdowns,
    plot_equity_curves,
    plot_regime_bars,
    plot_vrp_distribution,
)
from vrp.reports.tables import (
    assign_regime,
    compute_regime_table,
    export_dataframe_to_latex,
    save_tables_to_disk,
)

__all__ = [
    "plot_vrp_distribution",
    "plot_equity_curves",
    "plot_drawdowns",
    "plot_regime_bars",
    "assign_regime",
    "compute_regime_table",
    "export_dataframe_to_latex",
    "save_tables_to_disk",
]

