"""Readers for simulation output: ASCII time series (.dat).

Every reader takes the path of the FILE itself, so the caller (a script or a test
fixture) decides where the data lives. Nothing in here assumes a folder layout.
"""

from pathlib import Path

import pandas as pd

COLUMNS_timeseries = ["istep", "time", "F_top", "F_bot", "Tmin", "Tmean", "Tmax", "Vmin", "Vrms", "Vmax", \
   "eta_min", "eta_mean", "eta_max", "ra_eff", "Nu_top", "Nu_bot", "C_min", "C_mean", "C_max", "F_mean", "F_max", \
   "erupt_rate", "erupta", "erupt_heatflux", "entrainment", "Cmass_error", "H_int", "r_innercore", "Tsurf", "Tcmb", \
   "IngassedH2O", "OutputtedNotEruptedH2O", "SaturationOutgassH2O", "EruptedH2O", "SurfOceanMass3D", "TotH2OMassOceanPlusMantle", \
   "intruda", "erupta_TTG", "intruda_TTG", "TTG1", "TTG2", "TTG3"]
COLUMNS_crustalmass = ["timestep", "time", "lowP", "medP", "highP"]
COLUMNS_plates = ["istep", "time", "Rtp_vol", "Rtp_surf", "mobility", "f80"]
COLUMNS_potential_temp = ["time", "temp", "t200", "sd200", "t400", "sd400"]


def _read_table(path, columns, skiprows) -> pd.DataFrame:
    """Read whitespace-separated columns from `path` and name them."""
    # "c" engine is faster than "python"  
    df = pd.read_table(Path(path), sep=r"\s+", engine="c", header=None,
                       skiprows=skiprows, usecols=range(len(columns)))
    return df.set_axis(columns, axis=1)


def read_timeseries(path) -> pd.DataFrame:
    """Read the main time-series file (earthDIM_time.dat; one header line)."""
    return _read_table(path, COLUMNS_timeseries, skiprows=1)


def read_crustalmass(path) -> pd.DataFrame:
    """Read the crustal-mass file (TTGmass.dat; no header)."""
    return _read_table(path, COLUMNS_crustalmass, skiprows=0)


def read_plates(path) -> pd.DataFrame:
    """Read the plate-analysis file (earthDIM_plates_analyse.dat; one header line)."""
    return _read_table(path, COLUMNS_plates, skiprows=1)


def read_potential_temp(path) -> pd.DataFrame:
    """Read the potential-temperature file (potentialT.dat; no header)."""
    return _read_table(path, COLUMNS_potential_temp, skiprows=0)
