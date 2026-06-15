"""Shared action engine: the one code path for perception and commits.

Both the HTTP service (Tier 2) and the in-process agent client call these
functions, so there is a single, consistently-instrumented implementation of
perceive / move / push. Metrics events are emitted here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .metrics import EventType, MetricsLogger
from .store import SQLiteStore, build_move, build_push
from .types import Cell, CommitResult, Coord


@dataclass
class Observation:
    agent_id: str
    position: Coord
    cells: dict[Coord, Cell]

    def version(self, coord: Coord) -> int:
        return self.cells[coord].version

    def is_free(self, coord: Coord) -> bool:
        c = self.cells.get(coord)
        return c is not None and c.occupant is None and c.terrain != "wall"


def _log(metrics: Optional[MetricsLogger], agent_id: str, etype: EventType, **data) -> None:
    if metrics is not None:
        metrics.log(agent_id, etype, **data)


def perceive(store: SQLiteStore, agent_id: str, radius: int = 1,
             metrics: Optional[MetricsLogger] = None) -> Optional[Observation]:
    pos = store.find_agent(agent_id)
    if pos is None:
        return None
    window = store.window(pos, radius)
    _log(metrics, agent_id, EventType.PERCEIVE, position=list(pos), radius=radius)
    return Observation(agent_id=agent_id, position=pos, cells=window)


def apply_move(store: SQLiteStore, agent_id: str, origin: Coord, target: Coord,
               versions: dict[Coord, int],
               metrics: Optional[MetricsLogger] = None) -> CommitResult:
    _log(metrics, agent_id, EventType.COMMIT_ATTEMPT, type="move", target=list(target))
    rs, pc, mu = build_move(agent_id, origin, target, versions)
    result = store.conditional_atomic_commit(rs, pc, mu)
    _log(metrics, agent_id, EventType.COMMIT_RESULT, status=result.status.value, reason=result.reason)
    return result


def apply_push(store: SQLiteStore, agent_id: str, agent_cell: Coord, box_cell: Coord,
               dest: Coord, box_id: str, versions: dict[Coord, int],
               metrics: Optional[MetricsLogger] = None) -> CommitResult:
    _log(metrics, agent_id, EventType.COMMIT_ATTEMPT, type="push", dest=list(dest))
    rs, pc, mu = build_push(agent_id, agent_cell, box_cell, dest, box_id, versions)
    result = store.conditional_atomic_commit(rs, pc, mu)
    _log(metrics, agent_id, EventType.COMMIT_RESULT, status=result.status.value, reason=result.reason)
    return result
