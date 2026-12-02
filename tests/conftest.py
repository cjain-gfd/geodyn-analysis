from pathlib import Path

import pytest

from geodyn import db
from geodyn.api import create_app

# Paths are built from the location of THIS file, so they work from any working
# directory and on any machine (including CI).
REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "sample_data" / "model_01"


def _data_file(name: str) -> Path:
    path = MODEL_DIR / name
    if not path.is_file():
        pytest.fail(f"Test data file not found: {path}")
    return path


def _count_records(path: Path, header_lines: int) -> int:
    """Count data rows straight from the raw text (independent of the readers under test)."""
    with path.open() as fh:
        n_lines = sum(1 for line in fh if line.strip())
    return n_lines - header_lines


@pytest.fixture
def timeseries_path():
    return _data_file("earthDIM_time.dat")


@pytest.fixture
def crustalmass_path():
    return _data_file("TTGmass.dat")


@pytest.fixture
def plates_path():
    return _data_file("earthDIM_plates_analyse.dat")


@pytest.fixture
def potential_temp_path():
    return _data_file("potentialT.dat")


@pytest.fixture
def par_path():
    return _data_file("earthDIM_parameters.dat")


@pytest.fixture
def total_timesteps(timeseries_path):
    """Number of timesteps in the time-series file (one header line)."""
    return _count_records(timeseries_path, header_lines=1)


@pytest.fixture
def total_frames(plates_path):
    """Number of frames in the plates file (one header line)."""
    return _count_records(plates_path, header_lines=1)


@pytest.fixture
def engine(tmp_path):
    """A throwaway SQLite database, so tests need no running PostgreSQL."""
    eng = db.get_engine(f"sqlite:///{tmp_path / 'test.db'}")
    db.init_db(eng)
    return eng


@pytest.fixture
def client(engine):
    from fastapi.testclient import TestClient

    return TestClient(create_app(engine))
