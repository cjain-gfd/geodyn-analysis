import numpy as np
import pandas as pd
import pytest

from geodyn.analysis import determine_domain_scaling, heat_flow_bot, heat_flow_top
from geodyn.derive import (
    DERIVED_PLATES,
    DERIVED_TIMESERIES,
    derive_crustalmass,
    derive_plates,
    derive_potential_temp,
    derive_timeseries,
    seconds_in_Myr,
    time_to_myr,
)
from geodyn.io import read_crustalmass, read_plates, read_potential_temp, read_timeseries


def test_time_to_myr_of_one_million_years():
    assert time_to_myr(seconds_in_Myr) == pytest.approx(1.0)
    np.testing.assert_allclose(time_to_myr([0.0, 2 * seconds_in_Myr]), [0.0, 2.0])


def test_derive_timeseries_adds_columns_and_leaves_input_untouched(timeseries_path):
    df = read_timeseries(timeseries_path)
    before = df.copy()
    out = derive_timeseries(df, window=5)
    for column in DERIVED_TIMESERIES:
        assert column in out.columns
    pd.testing.assert_frame_equal(df, before)


def test_heat_flow_columns_match_the_analysis_functions(timeseries_path):
    df = read_timeseries(timeseries_path)
    out = derive_timeseries(df)
    np.testing.assert_allclose(out["Qtop_TW"], heat_flow_top(df["F_top"]))
    np.testing.assert_allclose(out["Qbot_TW"], heat_flow_bot(df["F_bot"]))


def test_smoothing_window_of_one_changes_nothing(timeseries_path):
    df = read_timeseries(timeseries_path)
    out = derive_timeseries(df, window=1)
    np.testing.assert_allclose(out["Tmean_smooth"], df["Tmean"])
    np.testing.assert_allclose(out["Vrms_smooth"], df["Vrms"])


def test_smoothing_reduces_the_spread(timeseries_path):
    df = read_timeseries(timeseries_path)
    out = derive_timeseries(df, window=5)
    assert out["Vrms_smooth"].std() <= df["Vrms"].std()


def test_derive_plates_adds_smoothed_mobility(plates_path):
    df = read_plates(plates_path)
    out = derive_plates(df, window=3)
    assert DERIVED_PLATES[0] in out.columns
    assert len(out) == len(df)


def test_crustal_mass_is_cumulative_and_scaled(crustalmass_path, par_path):
    df = read_crustalmass(crustalmass_path)
    scaling = determine_domain_scaling(par_path)
    mass = derive_crustalmass(df, scaling)["TTG_mass_kg"].to_numpy()
    assert np.all(np.diff(mass) >= 0.0), "cumulative mass must not decrease"
    expected_total = (df["lowP"] + df["medP"] + df["highP"]).sum() * scaling
    assert mass[-1] == pytest.approx(expected_total)


def test_potential_temp_is_t200_plus_sd200_with_known_values(tmp_path):
    # columns: time temp t200 sd200 t400 sd400
    path = tmp_path / "potentialT.dat"
    path.write_text("0.0 1500.0 1400.0 10.0 1450.0 5.0\n1.0 1510.0 1300.0 25.5 1350.0 5.0\n")
    out = derive_potential_temp(read_potential_temp(path))
    np.testing.assert_allclose(out["potential_T"], [1410.0, 1325.5])


def test_potential_temp_matches_sample_data_and_leaves_input_untouched(potential_temp_path):
    df = read_potential_temp(potential_temp_path)
    before = df.copy()
    out = derive_potential_temp(df)
    np.testing.assert_allclose(out["potential_T"], df["t200"] + df["sd200"])
    pd.testing.assert_frame_equal(df, before)
