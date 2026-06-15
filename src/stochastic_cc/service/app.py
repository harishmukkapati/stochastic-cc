"""FastAPI coordination service over the Conditional Atomic Commit.

Endpoints
---------
GET  /state/{agent_id}    perceive a window of state (cells + versions)
POST /action/move         submit a move; routed through one atomic commit
POST /action/push         submit a push (multi-cell, all-or-nothing)

The service is a thin, stateless translator: it turns an agent's perceived
versions + intent into a CAC and maps the result to an HTTP status:

    committed -> 200    conflict (stale read) -> 409    rejected (precondition) -> 422

Every request emits structured metrics events (PERCEIVE / COMMIT_ATTEMPT /
COMMIT_RESULT) so that `q`, oracle cost, and abort rate can be measured later.
"""

from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ..core import engine
from ..core.metrics import MetricsLogger
from ..core.store import SQLiteStore
from ..core.types import Cell, CommitResult, CommitStatus, Coord

_STATUS_TO_HTTP = {
    CommitStatus.COMMITTED: 200,
    CommitStatus.CONFLICT: 409,
    CommitStatus.REJECTED: 422,
}


def _parse_coord(key: str) -> Coord:
    x, y = key.split(",")
    return (int(x), int(y))


def _cell_dict(c: Cell) -> dict:
    return {"x": c.x, "y": c.y, "occupant": c.occupant, "obj": c.obj,
            "terrain": c.terrain, "version": c.version}


def _versions(raw: dict[str, int]) -> dict[Coord, int]:
    return {_parse_coord(k): v for k, v in raw.items()}


class MoveRequest(BaseModel):
    agent_id: str
    origin: tuple[int, int]
    target: tuple[int, int]
    versions: dict[str, int]  # {"x,y": version} for every cell the decision used


class PushRequest(BaseModel):
    agent_id: str
    agent_cell: tuple[int, int]
    box_cell: tuple[int, int]
    dest: tuple[int, int]
    box_id: str
    versions: dict[str, int]


def create_app(store: SQLiteStore, metrics: Optional[MetricsLogger] = None,
               radius: int = 1) -> FastAPI:
    app = FastAPI(title="stochastic-cc coordination service")
    metrics = metrics or MetricsLogger(run_id="service")
    app.state.store = store
    app.state.metrics = metrics

    def _commit_response(result: CommitResult) -> JSONResponse:
        body: dict = {"status": result.status.value, "reason": result.reason}
        if result.ok:
            body["versions"] = {f"{x},{y}": v for (x, y), v in result.versions.items()}
        else:
            body["deltas"] = [_cell_dict(c) for c in result.deltas.values()]
        return JSONResponse(status_code=_STATUS_TO_HTTP[result.status], content=body)

    @app.get("/state/{agent_id}")
    def get_state(agent_id: str):
        obs = engine.perceive(store, agent_id, radius=radius, metrics=metrics)
        if obs is None:
            return JSONResponse(status_code=404, content={"error": "agent_not_found"})
        return {
            "agent_id": agent_id,
            "position": list(obs.position),
            "radius": radius,
            "cells": [_cell_dict(c) for c in obs.cells.values()],
        }

    @app.post("/action/move")
    def post_move(req: MoveRequest):
        versions = _versions(req.versions)
        if req.origin not in versions or req.target not in versions:
            return JSONResponse(status_code=400,
                                content={"error": "versions must include origin and target"})
        result = engine.apply_move(store, req.agent_id, req.origin, req.target,
                                   versions, metrics=metrics)
        return _commit_response(result)

    @app.post("/action/push")
    def post_push(req: PushRequest):
        versions = _versions(req.versions)
        needed = {req.agent_cell, req.box_cell, req.dest}
        if not needed.issubset(versions):
            return JSONResponse(status_code=400,
                                content={"error": "versions must include agent_cell, box_cell, dest"})
        result = engine.apply_push(store, req.agent_id, req.agent_cell, req.box_cell,
                                   req.dest, req.box_id, versions, metrics=metrics)
        return _commit_response(result)

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    return app


# Run with:  uvicorn --factory stochastic_cc.service.app:make_default_app
# (factory pattern => no DB side effects at import time, e.g. during tests).
# Configure via STOCHASTIC_CC_DB / STOCHASTIC_CC_EVENTS / STOCHASTIC_CC_RUN.
def make_default_app() -> FastAPI:
    db = os.environ.get("STOCHASTIC_CC_DB", "stochastic_cc.db")
    store = SQLiteStore(db)
    log_path = os.environ.get("STOCHASTIC_CC_EVENTS")
    metrics = MetricsLogger(path=log_path, run_id=os.environ.get("STOCHASTIC_CC_RUN", "service"))
    return create_app(store, metrics)
