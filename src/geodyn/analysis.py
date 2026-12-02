"""Analysis functions.

Currently only work with 2D spherical annulus geometry domain.
"""

import math
import re

import numpy as np
import pandas as pd

# Constants are defined here
earth_radius = 6371.e3
core_radius = 3481.e3


def mean_field(field: np.ndarray) -> float:
    """Average of a field over time."""
    return float(np.mean(field))


def moving_avg_field(field: pd.Series | pd.DataFrame, window: int) -> pd.Series | pd.DataFrame:
    """Moving average of a pandas Series/DataFrame with a given window size."""
    return field.rolling(window, min_periods=1).mean()


def rms_field(field: np.ndarray) -> float:
    """Root-mean-square of a field."""
    return float(np.sqrt(np.mean(np.square(field))))


def cumulative_mass(lowP: np.ndarray, medP: np.ndarray, highP: np.ndarray, scaling: float) -> np.ndarray:
    """Cumulative mass of continental crust (scaled, kg).

    `scaling` is the factor that scales the model domain up to a 3D Earth; get it
    from determine_domain_scaling(parameter_file).
    """
    if lowP.shape != medP.shape:
        raise ValueError(f"lowP and medP must have the same shape, got {lowP.shape} and {medP.shape}")
    elif lowP.shape != highP.shape:
        raise ValueError(f"lowP and highP must have the same shape, got {lowP.shape} and {highP.shape}")
    return np.cumsum(np.add(lowP, np.add(medP, highP))) * scaling


def determine_domain_scaling(path) -> float:
    """Factor that scales the model domain up to a 3D Earth.

    `path` is the parameter file itself (earthDIM_parameters.dat). Raises ValueError
    if NYTOT or ASPECT_RATIO is missing, or if the domain shape is not recognised.
    """
    nytot = None
    aspect_ratio = []
    with open(path, "r") as file:
        for row in file:
            if row.find('NYTOT') != -1:
                nytot = int(re.findall(r'\d+\.?\d*', row)[0])
            if row.find('ASPECT_RATIO') != -1:
                for x in row.replace(',', ' ').split():
                    try:
                        num = float(x) if '.' in x else int(x)
                        aspect_ratio.append(num)
                    except ValueError:
                        continue
    if nytot is None:
        raise ValueError(f"NYTOT not found in {path}")
    if len(aspect_ratio) < 2:
        raise ValueError(f"ASPECT_RATIO with two values not found in {path}")

    angle = round(aspect_ratio[1], 2)
    if angle == round(math.pi/2, 2):      # quadrant annulus domain
        return (nytot*16)/math.pi
    if angle == round(math.pi, 2):        # half annulus domain
        return (nytot*4)/math.pi
    if angle == round(math.pi*2, 2):      # full annulus domain
        return nytot/math.pi
    raise ValueError(f"Unrecognised domain (aspect ratio {aspect_ratio[1]}) in {path}")


def rms_velocity(vx: np.ndarray, vz: np.ndarray) -> float:
    """Root-mean-square velocity magnitude from two components."""
    if vx.shape != vz.shape:
        raise ValueError(f"vx and vz must have the same shape, got {vx.shape} and {vz.shape}")
    return float(np.sqrt(np.mean(vx**2 + vz**2)))


def heat_flow_top(field: np.ndarray) -> float:
    """Surface heat flow in TerraWatt."""
    area_earth = 4 * math.pi * earth_radius**2
    return (field*area_earth)/1e12


def heat_flow_bot(field: np.ndarray) -> float:
    """Core-mantle-boundary heat flow in TerraWatt."""
    area_core = 4 * math.pi * core_radius**2
    return (field*area_core)/1e12