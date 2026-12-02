import numpy as np

from geodyn.io import (
    COLUMNS_crustalmass,
    COLUMNS_plates,
    COLUMNS_potential_temp,
    COLUMNS_timeseries,
    read_crustalmass,
    read_plates,
    read_potential_temp,
    read_timeseries,
)


def test_read_timeseries_returns_expected_columns(timeseries_path, total_timesteps):
    df = read_timeseries(timeseries_path)
    assert list(df.columns) == COLUMNS_timeseries, "Error: Mismatch between expected and actual columns"
    assert df.shape == (total_timesteps, len(COLUMNS_timeseries)), "Error: Shape mismatch"
    # ensuring there are no negative temperatures
    assert np.min(df.Tmin) > 0., "Error: Negative temperatures"


def test_read_crustalmass_returns_expected_columns(crustalmass_path, total_timesteps):
    df = read_crustalmass(crustalmass_path)
    assert list(df.columns) == COLUMNS_crustalmass, "Error: Mismatch between expected and actual columns"
    # ensuring mass of TTG is non-negative
    assert np.min(df.lowP) >= 0., "Error: low-pressure TTG mass is negative."
    assert np.min(df.medP) >= 0., "Error: medium-pressure TTG mass is negative."
    assert np.min(df.highP) >= 0., "Error: high-pressure TTG mass is negative."
    assert len(df) == total_timesteps, "Error: Number of records do not match total timesteps"


def test_read_plates_returns_expected_columns(plates_path, total_frames):
    df = read_plates(plates_path)
    assert list(df.columns) == COLUMNS_plates, "Error: Mismatch between expected and actual columns"
    # ensuring mobility is non-negative
    assert np.min(df.mobility) >= 0., "Error: mobility is negative."
    assert len(df) == total_frames, "Error: Number of records do not match total frames"


def test_read_potential_temp_returns_expected_columns(potential_temp_path, total_frames):
    df = read_potential_temp(potential_temp_path)
    assert list(df.columns) == COLUMNS_potential_temp, "Error: Mismatch between expected and actual columns"
    assert len(df) == total_frames, "Error: Number of records do not match total frames"


def test_existence_parameter_file(par_path):
    # the par_path fixture already fails with a clear message if the file is missing
    assert par_path.is_file(), "No parameter file found"
