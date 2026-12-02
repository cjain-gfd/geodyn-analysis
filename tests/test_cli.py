import pytest

from geodyn import db
from geodyn.cli import main


def _url(tmp_path):
    return f"sqlite:///{tmp_path / 'cli.db'}"


def test_ingest_timeseries_default_quantities(tmp_path, timeseries_path, total_timesteps):
    url = _url(tmp_path)
    main(["run01", str(timeseries_path), "--database-url", url])
    engine = db.get_engine(url)
    assert db.list_runs(engine) == ["run01"]
    assert len(db.get_diagnostics(engine, "run01", "Vrms")) == total_timesteps


def test_second_kind_keeps_first_kind_in_same_run(
    tmp_path, timeseries_path, crustalmass_path, total_timesteps
):
    url = _url(tmp_path)
    main(["run01", str(timeseries_path), "--database-url", url])
    main(["run01", str(crustalmass_path), "--kind", "crustalmass", "--database-url", url])
    engine = db.get_engine(url)
    assert len(db.get_diagnostics(engine, "run01", "Vrms")) == total_timesteps
    assert len(db.get_diagnostics(engine, "run01", "lowP")) == total_timesteps


def test_potential_temp_uses_row_number_as_step(tmp_path, potential_temp_path, total_frames):
    url = _url(tmp_path)
    main(["run01", str(potential_temp_path), "--kind", "potential_temp", "--database-url", url])
    rows = db.get_diagnostics(db.get_engine(url), "run01", "temp")
    assert [r["step"] for r in rows] == list(range(total_frames))


def test_unknown_quantity_is_rejected(tmp_path, timeseries_path):
    with pytest.raises(SystemExit):
        main(["run01", str(timeseries_path), "--quantities", "Tmeen",
              "--database-url", _url(tmp_path)])
