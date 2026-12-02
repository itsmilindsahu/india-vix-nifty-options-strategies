"""Labels and validation for the pipeline's supported data modes."""

DATA_MODE_LABELS = {
    "real_options": "REAL NSE OPTIONS + REAL VIX/NIFTY",
    "simulated_bs": "SIMULATED PREMIUMS - not NSE prices",
    "synthetic": "SYNTHETIC - all data simulated",
}


def get_data_mode_label(data_mode: str) -> str:
    try:
        return DATA_MODE_LABELS[data_mode]
    except KeyError as exc:
        choices = ", ".join(DATA_MODE_LABELS)
        raise ValueError(f"Unknown data_mode {data_mode!r}; choose one of: {choices}") from exc
