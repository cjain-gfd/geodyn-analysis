"""REST API for browsing and adding stored simulation diagnostics.

Run locally:  uvicorn geodyn.api:create_app --factory --reload
Interactive docs are served at /docs.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import db


class Point(BaseModel):
    step: int
    sim_time: float
    quantity: str
    value: float


def create_app(engine=None) -> FastAPI:
    """Build the app; pass an engine in tests to use a throwaway database."""
    engine = engine or db.get_engine()
    db.init_db(engine)
    app = FastAPI(title="geodyn-analysis API", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/runs")
    def runs():
        return db.list_runs(engine)

    @app.get("/runs/{run_id}/diagnostics")
    def get_run_diagnostics(run_id: str, quantity: str | None = None):
        rows = db.get_diagnostics(engine, run_id, quantity)
        if not rows:
            raise HTTPException(status_code=404, detail="No diagnostics found for this run")
        return rows

    @app.post("/runs/{run_id}/diagnostics", status_code=201)
    def add_run_diagnostics(run_id: str, points: list[Point]):
        inserted = db.add_points(engine, run_id, [p.model_dump() for p in points])
        return {"run_id": run_id, "inserted": inserted}

    return app
