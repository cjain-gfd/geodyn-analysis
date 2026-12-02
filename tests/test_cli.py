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


def test_derive_stores_heat_flow_and_smoothed_series(tmp_path, timeseries_path, total_timesteps):
    url = _url(tmp_path)
    main(["run01", str(timeseries_path), "--derive", "--window", "5", "--database-url", url])
    engine = db.get_engine(url)
    for quantity in ("Qtop_TW", "Qbot_TW", "Tmean_smooth", "Vrms_smooth"):
        assert len(db.get_diagnostics(engine, "run01", quantity)) == total_timesteps


def test_derive_crustal_mass_stores_a_cumulative_series(
    tmp_path, crustalmass_path, par_path, total_timesteps
):
    url = _url(tmp_path)
    main(["run01", str(crustalmass_path), "--kind", "crustalmass", "--derive",
          "--par-file", str(par_path), "--database-url", url])
    rows = db.get_diagnostics(db.get_engine(url), "run01", "TTG_mass_kg")
    values = [r["value"] for r in rows]
    assert len(values) == total_timesteps
    assert values == sorted(values)


def test_derive_crustal_mass_needs_the_parameter_file(tmp_path, crustalmass_path):
    with pytest.raises(SystemExit):
        main(["run01", str(crustalmass_path), "--kind", "crustalmass", "--derive",
              "--database-url", _url(tmp_path)])


def test_derive_stores_potential_temperature(tmp_path, potential_temp_path, total_frames):
    url = _url(tmp_path)
    main(["run01", str(potential_temp_path), "--kind", "potential_temp", "--derive",
          "--database-url", url])
    engine = db.get_engine(url)
    potential = db.get_diagnostics(engine, "run01", "potential_T")
    assert len(potential) == total_frames
    assert [r["step"] for r in potential] == list(range(total_frames))
    # the default quantities of this kind are stored alongside the derived one
    assert len(db.get_diagnostics(engine, "run01", "t200")) == total_frames


def test_derive_potential_temperature_equals_t200_plus_sd200(tmp_path, potential_temp_path):
    from geodyn.io import read_potential_temp

    url = _url(tmp_path)
    main(["run01", str(potential_temp_path), "--kind", "potential_temp", "--derive",
          "--quantities", "potential_T", "--database-url", url])
    rows = db.get_diagnostics(db.get_engine(url), "run01", "potential_T")
    df = read_potential_temp(potential_temp_path)
    assert [r["value"] for r in rows] == pytest.approx(list(df["t200"] + df["sd200"]))
