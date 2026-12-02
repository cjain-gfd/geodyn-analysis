"""Generate small synthetic simulation output for tests and demos.

Usage:  python -m geodyn.sample_data data/sample
Synthetic data means no real (possibly unpublished) simulation output is committed.
"""

import sys
from pathlib import Path

import h5py
import numpy as np

COLUMNS = ["step", "time", "rms_velocity", "mean_temperature", "surface_heat_flux"]


def write_sample_run(directory, name="run01", n_steps=200, nx=64, nz=32, seed=0):
    """Write <name>_time.dat and <name>_<n_steps>.h5; return both paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    steps = np.arange(1, n_steps + 1)
    time = steps * 1.0e-4
    rms_v = 50 + 30 * np.exp(-steps / 60.0) * np.cos(steps / 12.0) + rng.normal(0, 1, n_steps)
    mean_t = 0.5 + 0.1 * (1 - np.exp(-steps / 80.0)) + rng.normal(0, 0.002, n_steps)
    heat_flux = 5 + 2 * np.exp(-steps / 40.0) + rng.normal(0, 0.05, n_steps)

    data = np.column_stack([steps, time, rms_v, mean_t, heat_flux])
    dat_path = directory / f"{name}_time.dat"
    np.savetxt(
        dat_path,
        data,
        header=" ".join(COLUMNS),
        fmt=["%d", "%.6e", "%.6e", "%.6e", "%.6e"],
    )

    z = np.linspace(0.0, 1.0, nz)
    temperature = np.tile(1.0 - z, (nx, 1)) + 0.05 * rng.normal(size=(nx, nz))
    h5_path = directory / f"{name}_{n_steps:05d}.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("temperature", data=temperature)
        f.create_dataset("vx", data=rng.normal(size=(nx, nz)))
        f.create_dataset("vz", data=rng.normal(size=(nx, nz)))
    return dat_path, h5_path


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "data/sample"
    dat, h5 = write_sample_run(target)
    print(f"Wrote {dat} and {h5}")
