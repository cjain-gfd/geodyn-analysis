"""Storage of simulation diagnostics in a SQL database (PostgreSQL or SQLite).

Diagnostics are stored in long format: one row per (run, step, quantity).
Grafana's time-series panel needs a timestamp, but simulation time is not wall-clock
time, so each model step is mapped to EPOCH + step seconds in the `ts` column.
"""

import os
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    insert,
    select,
)

EPOCH = datetime(2000, 1, 1)

metadata = MetaData()
diagnostics = Table(
    "diagnostics",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(64), nullable=False, index=True),
    Column("step", Integer, nullable=False),
    Column("sim_time", Float),
    Column("ts", DateTime, nullable=False),
    Column("quantity", String(64), nullable=False),
    Column("value", Float, nullable=False),
)


def get_engine(url=None):
    """Create an engine from `url`, or $DATABASE_URL, or a local SQLite file."""
    url = url or os.environ.get("DATABASE_URL", "sqlite:///geodyn.db")
    return create_engine(url)


def init_db(engine) -> None:
    """Create the tables if they do not exist yet."""
    metadata.create_all(engine)


def add_points(engine, run_id: str, points: list[dict], replace: bool = False) -> int:
    """Insert points {step, sim_time, quantity, value}.

    With replace=True, existing rows of this run are replaced, but only for the
    quantities being written, so other quantities of the same run (for example from
    a different input file) are kept.
    """
    records = [
        {
            "run_id": run_id,
            "step": int(p["step"]),
            "sim_time": float(p["sim_time"]),
            "ts": EPOCH + timedelta(seconds=int(p["step"])),
            "quantity": str(p["quantity"]),
            "value": float(p["value"]),
        }
        for p in points
    ]
    with engine.begin() as conn:
        if replace:
            quantities = {r["quantity"] for r in records}
            conn.execute(
                delete(diagnostics).where(
                    diagnostics.c.run_id == run_id,
                    diagnostics.c.quantity.in_(quantities),
                )
            )
        if records:
            conn.execute(insert(diagnostics), records)
    return len(records)


def ingest_timeseries(
    engine, run_id: str, df: pd.DataFrame, step_col="step", time_col="time", quantities=None
) -> int:
    """Store selected columns of a wide time-series DataFrame (replacing earlier values)."""
    if quantities is None:
        quantities = [c for c in df.columns if c not in (step_col, time_col)]
    long = df.melt(
        id_vars=[step_col, time_col],
        value_vars=list(quantities),
        var_name="quantity",
        value_name="value",
    )
    points = [
        {
            "step": row[step_col],
            "sim_time": row[time_col],
            "quantity": row["quantity"],
            "value": row["value"],
        }
        for row in long.to_dict("records")
    ]
    return add_points(engine, run_id, points, replace=True)


def list_runs(engine) -> list[str]:
    """Return all run ids, sorted."""
    stmt = select(diagnostics.c.run_id).distinct().order_by(diagnostics.c.run_id)
    with engine.connect() as conn:
        return [row[0] for row in conn.execute(stmt)]


def get_diagnostics(engine, run_id: str, quantity: str | None = None) -> list[dict]:
    """Return stored points for a run, optionally filtered by quantity, ordered by step."""
    stmt = (
        select(
            diagnostics.c.step,
            diagnostics.c.sim_time,
            diagnostics.c.quantity,
            diagnostics.c.value,
        )
        .where(diagnostics.c.run_id == run_id)
        .order_by(diagnostics.c.step, diagnostics.c.quantity)
    )
    if quantity is not None:
        stmt = stmt.where(diagnostics.c.quantity == quantity)
    with engine.connect() as conn:
        return [dict(row._mapping) for row in conn.execute(stmt)]
