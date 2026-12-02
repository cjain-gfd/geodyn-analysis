import shutil

import numpy as np
import pytest

from geodyn.derive import seconds_in_Myr
from geodyn.plots import Panel, main, make_diagnostics_figure, plot_panels


def test_time_axis_is_in_myr():
    t = np.array([0.0, 1.0, 2.0]) * seconds_in_Myr
    fig = plot_panels([Panel(t, [1, 2, 3], "A"), Panel(t, [3, 2, 1], "B")])
    assert len(fig.axes) == 2
    assert fig.axes[-1].get_xlabel() == "Time (Myr)"
    np.testing.assert_allclose(fig.axes[0].lines[0].get_xdata(), [0.0, 1.0, 2.0])
    assert fig.axes[0].get_xlim() == (0.0, 2.0)


def test_at_least_one_panel_is_required():
    with pytest.raises(ValueError):
        plot_panels([])


def test_diagnostics_figure_has_three_labelled_panels(timeseries_path):
    fig = make_diagnostics_figure(timeseries_path.parent, window=3)
    assert [ax.get_ylabel() for ax in fig.axes] == [
        "Potential T (°C)",
        "Mobility (moving avg.)",
        "TTG mass (kg)",
    ]
    for ax in fig.axes:
        assert len(ax.lines) == 1
        assert len(ax.lines[0].get_ydata()) > 0


def test_command_line_writes_an_image(tmp_path, timeseries_path):
    out = tmp_path / "figure.png"
    main([str(timeseries_path.parent), "-o", str(out), "--dpi", "50"])
    assert out.stat().st_size > 0


def test_command_line_reports_missing_input_files(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path), "-o", str(tmp_path / "figure.png")])


def test_potential_temperature_panel_plots_t200_plus_sd200(tmp_path, timeseries_path):
    model = tmp_path / "model"
    shutil.copytree(timeseries_path.parent, model)
    # columns: time temp t200 sd200 t400 sd400 (temp is deliberately different)
    (model / "potentialT.dat").write_text(
        "0.0 9999.0 1400.0 10.0 0.0 0.0\n"
        f"{seconds_in_Myr} 9999.0 1300.0 25.5 0.0 0.0\n"
    )
    fig = make_diagnostics_figure(model)
    line = fig.axes[0].lines[0]
    np.testing.assert_allclose(line.get_ydata(), [1410.0, 1325.5])
    np.testing.assert_allclose(line.get_xdata(), [0.0, 1.0])
