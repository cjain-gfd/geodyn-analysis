"""Derived quantities: the analysis functions applied to the simulation output.

These functions return NEW DataFrames (the input is never modified). The derived
columns can be stored by `geodyn-ingest --derive` and are used by the plots.
"""

import numpy as np
import pandas as pd

from .analysis import cumulative_mass, heat_flow_bot, heat_flow_top, moving_avg_field

seconds_in_Myr = 3.15576e13  # 1 Myr in seconds (Julian years)

DERIVED_TIMESERIES = ["Qtop_TW", "Qbot_TW", "Tmean_smooth", "Vrms_smooth"]
DERIVED_PLATES = ["mobility_smooth"]
DERIVED_CRUSTALMASS = ["TTG_mass_kg"]
DERIVED_POTENTIAL_TEMP = ["potential_T"]


def time_to_myr(time_s) -> np.ndarray:
    """Convert model time from seconds to million years."""
    return np.asarray(time_s, dtype=float) / seconds_in_Myr


def derive_timeseries(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Add surface/CMB heat flow (TW) and smoothed mean temperature and rms velocity."""
    out = df.copy()
    out["Qtop_TW"] = heat_flow_top(df["F_top"])
    out["Qbot_TW"] = heat_flow_bot(df["F_bot"])
    out["Tmean_smooth"] = moving_avg_field(df["Tmean"], window)
    out["Vrms_smooth"] = moving_avg_field(df["Vrms"], window)
    return out


def derive_plates(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Add the moving average of plate mobility."""
    out = df.copy()
    out["mobility_smooth"] = moving_avg_field(df["mobility"], window)
    return out


def derive_potential_temp(df: pd.DataFrame) -> pd.DataFrame:
    """Add the potential temperature in degrees C: t200 + sd200 in every row.

    This is the single definition used by the plots and by `geodyn-ingest --derive`.
    """
    out = df.copy()
    out["potential_T"] = df["t200"] + df["sd200"]
    return out


def derive_crustalmass(df: pd.DataFrame, scaling: float) -> pd.DataFrame:
    """Add the cumulative TTG mass (kg), scaled up to a 3D Earth.

    `scaling` comes from analysis.determine_domain_scaling(parameter_file).
    """
    out = df.copy()
    out["TTG_mass_kg"] = cumulative_mass(
        df["lowP"].to_numpy(), df["medP"].to_numpy(), df["highP"].to_numpy(), scaling
    )
    return out
