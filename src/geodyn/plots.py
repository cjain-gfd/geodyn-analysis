"""Diagnostic figures from simulation output.

Command line:  geodyn-plot sample_data/model_01 -o docs/diagnostics.png --window 10

The figure has three panels over time in Myr: potential temperature (t200 + sd200),
the moving average of plate mobility, and the cumulative TTG mass.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from . import io
from .analysis import cumulative_mass, determine_domain_scaling, moving_avg_field
from .derive import derive_potential_temp, time_to_myr

# Standard file names inside a model folder
potential_temp_file = "potentialT.dat"
plates_file = "earthDIM_plates_analyse.dat"
crustalmass_file = "TTGmass.dat"
parameter_file = "earthDIM_parameters.dat"

palette = ("#c0575f", "#ffbd6b", "#3fb0b8")
mpl.rcParams['font.sans-serif'] = "Helvetica"

@dataclass
class Panel:
    """One panel: a curve of `values` against model time in seconds."""

    time_s: np.ndarray
    values: np.ndarray
    ylabel: str
    color: str = palette[0]


def plot_panels(panels: list[Panel], xlabel: str = "Time (Myr)") -> Figure:
    """Stack the panels vertically with a shared time axis in Myr."""
    if not panels:
        raise ValueError("At least one panel is required")
    fig = Figure(figsize=(7, 2 * len(panels)), dpi=600)
    axes = fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
    x_max = 0.0
    for ax, panel in zip(axes, panels):
        t_myr = time_to_myr(panel.time_s)
        ax.plot(t_myr, np.asarray(panel.values, dtype=float), color=panel.color, linewidth=1)
        ax.set_ylabel(panel.ylabel)
        ax.tick_params(direction="in", top=True, right=True, labelbottom=True)
        x_max = max(x_max, float(np.max(t_myr)))
    axes[-1].set_xlabel(xlabel)
    axes[0].set_xlim(0.0, x_max)
    axes[0].set_ylim(1400., 1800.)
    axes[1].set_ylim(0., 3.)    
    fig.tight_layout()
    return fig


def make_diagnostics_figure(model_dir, window: int = 10) -> Figure:
    """Build the three-panel figure from the files in `model_dir`."""
    d = Path(model_dir)
    potential = derive_potential_temp(io.read_potential_temp(d / potential_temp_file))
    plates = io.read_plates(d / plates_file)
    ttg = io.read_crustalmass(d / crustalmass_file)
    scaling = determine_domain_scaling(d / parameter_file)
    mass = cumulative_mass(
        ttg["lowP"].to_numpy(), ttg["medP"].to_numpy(), ttg["highP"].to_numpy(), scaling
    )
    mobility = moving_avg_field(plates["mobility"], window)
    return plot_panels(
        [
            Panel(potential["time"].to_numpy(), potential["potential_T"].to_numpy(),"Potential T (°C)", palette[0]),
            Panel(plates["time"].to_numpy(), mobility.to_numpy(), "Mobility (moving avg.)", palette[1]),
            Panel(ttg["time"].to_numpy(), mass, "TTG mass (kg)", palette[2]),
        ]
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="geodyn-plot", description="Plot potential T, mobility and cumulative TTG mass over time."
    )
    parser.add_argument("model_dir", help="Folder with the model's .dat files")
    parser.add_argument("-o", "--output", default="diagnostics.png", help="Output image file")
    parser.add_argument("--window", type=int, default=10,
                        help="Moving-average window for mobility, in output steps")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)
    try:
        fig = make_diagnostics_figure(args.model_dir, args.window)
    except FileNotFoundError as err:
        parser.error(f"Missing input file: {err.filename}")
    fig.savefig(args.output, dpi=args.dpi)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
