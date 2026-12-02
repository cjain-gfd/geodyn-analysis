import math

import numpy as np
import pandas as pd
import pytest

from geodyn.analysis import (
    cumulative_mass,
    determine_domain_scaling,
    earth_radius,
    heat_flow_bot,
    heat_flow_top,
    mean_field,
    moving_avg_field,
    rms_field,
    rms_velocity,
)


@pytest.mark.parametrize("value", [0.0, 300.0, 1600.0])
def test_mean_of_uniform_field_is_the_constant(value):
    field = np.full((16, 8), value)
    assert mean_field(field) == pytest.approx(value)


def test_moving_avg_of_constant_field():
    s = pd.Series(np.ones(50))
    assert moving_avg_field(s, 5).mean() == pytest.approx(1.0)


def test_moving_avg_of_ramp_uses_partial_windows_at_start():
    s = pd.Series([0.0, 2.0, 4.0, 6.0])
    result = moving_avg_field(s, 2)
    np.testing.assert_allclose(result.to_numpy(), [0.0, 1.0, 3.0, 5.0])


def test_rms_of_constant_field():
    assert rms_field(np.full((4, 4), -3.0)) == pytest.approx(3.0)


def test_cumulative_mass_known_values():
    low = np.array([1.0, 2.0, 3.0])
    med = np.array([1.0, 1.0, 1.0])
    high = np.array([0.0, 0.0, 1.0])
    # per-step totals are [2, 3, 5]; cumulative [2, 5, 10]; scaled by 2
    np.testing.assert_allclose(cumulative_mass(low, med, high, 2.0), [4.0, 10.0, 20.0])


def test_cumulative_mass_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        cumulative_mass(np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 4)), 1.0)


@pytest.mark.parametrize(
    "angle, factor",
    [(math.pi / 2, 16 / math.pi), (math.pi, 4 / math.pi), (2 * math.pi, 1 / math.pi)],
)
def test_domain_scaling_for_each_domain_type(tmp_path, angle, factor):
    par = tmp_path / "pars.dat"
    par.write_text(f" NYTOT = 100\n ASPECT_RATIO = 1.0, {angle:.8f}\n")
    assert determine_domain_scaling(par) == pytest.approx(100 * factor, rel=1e-6)


def test_domain_scaling_rejects_unknown_domain(tmp_path):
    par = tmp_path / "pars.dat"
    par.write_text(" NYTOT = 100\n ASPECT_RATIO = 1.0, 1.0\n")
    with pytest.raises(ValueError):
        determine_domain_scaling(par)


def test_domain_scaling_requires_nytot(tmp_path):
    par = tmp_path / "pars.dat"
    par.write_text(" ASPECT_RATIO = 1.0, 3.14159265\n")
    with pytest.raises(ValueError):
        determine_domain_scaling(par)


def test_domain_scaling_on_sample_parameter_file(par_path):
    assert determine_domain_scaling(par_path) > 0.0


def test_heat_flow_top_of_unit_flux_equals_earth_surface_area_in_tw():
    expected = 4 * math.pi * earth_radius**2 / 1e12
    np.testing.assert_allclose(heat_flow_top(np.array([0.0, 1.0])), [0.0, expected])


def test_heat_flow_bot_scales_linearly_with_flux():
    assert heat_flow_bot(2.0) == pytest.approx(2 * heat_flow_bot(1.0))


def test_rms_velocity_of_known_vector():
    vx = np.full((5, 5), 3.0)
    vz = np.full((5, 5), 4.0)
    assert rms_velocity(vx, vz) == pytest.approx(5.0)


def test_rms_velocity_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        rms_velocity(np.zeros((3, 3)), np.zeros((3, 4)))
