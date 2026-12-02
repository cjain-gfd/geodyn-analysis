import pytest

from geodyn import db
from geodyn.io import read_timeseries

# Quantities from the real time-series columns that we store and serve.
QUANTITIES = ["Tmean", "Vrms", "F_top"]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_unknown_run_returns_404(client):
    assert client.get("/runs/nope/diagnostics").status_code == 404


def test_post_then_get_roundtrip(client):
    points = [
        {"step": 1, "sim_time": 0.1, "quantity": "Vrms", "value": 10.0},
        {"step": 2, "sim_time": 0.2, "quantity": "Vrms", "value": 12.0},
        {"step": 1, "sim_time": 0.1, "quantity": "Tmean", "value": 0.5},
    ]
    response = client.post("/runs/test/diagnostics", json=points)
    assert response.status_code == 201
    assert response.json()["inserted"] == 3

    assert client.get("/runs").json() == ["test"]
    only_velocity = client.get("/runs/test/diagnostics", params={"quantity": "Vrms"}).json()
    assert [row["value"] for row in only_velocity] == [10.0, 12.0]


def test_post_rejects_invalid_payload(client):
    response = client.post("/runs/test/diagnostics", json=[{"step": "not-a-number"}])
    assert response.status_code == 422


def test_ingest_timeseries_is_idempotent(engine, client, timeseries_path, total_timesteps):
    df = read_timeseries(timeseries_path)
    first = db.ingest_timeseries(
        engine, "run01", df, step_col="istep", time_col="time", quantities=QUANTITIES
    )
    second = db.ingest_timeseries(  # re-ingest replaces, not duplicates
        engine, "run01", df, step_col="istep", time_col="time", quantities=QUANTITIES
    )
    assert first == second == total_timesteps * len(QUANTITIES)
    rows = client.get("/runs/run01/diagnostics", params={"quantity": "Vrms"}).json()
    assert len(rows) == total_timesteps


@pytest.mark.parametrize("quantity", QUANTITIES)
def test_all_quantities_are_stored(engine, timeseries_path, total_timesteps, quantity):
    df = read_timeseries(timeseries_path)
    db.ingest_timeseries(
        engine, "run01", df, step_col="istep", time_col="time", quantities=QUANTITIES
    )
    assert len(db.get_diagnostics(engine, "run01", quantity)) == total_timesteps
