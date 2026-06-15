"""Environment client -- the only channel an agent has to the world.

``LocalClient`` talks to an in-process store via the shared engine (fast, used
for tests and single-process runs). An HTTP client with the same interface can
be added later for distributed runs; agents are written against this interface,
not the store, preserving the blind-operator boundary.
"""

from __future__ import annotations

from typing import Optional, Protocol

from ..core import engine
from ..core.engine import Observation
from ..core.metrics import MetricsLogger
from ..core.store import SQLiteStore
from ..core.types import CommitResult, Coord


class EnvClient(Protocol):
    def perceive(self, agent_id: str) -> Optional[Observation]: ...
    def move(self, agent_id: str, origin: Coord, target: Coord,
             versions: dict[Coord, int]) -> CommitResult: ...
    def push(self, agent_id: str, agent_cell: Coord, box_cell: Coord, dest: Coord,
             box_id: str, versions: dict[Coord, int]) -> CommitResult: ...


class LocalClient:
    def __init__(self, store: SQLiteStore, metrics: Optional[MetricsLogger] = None,
                 radius: int = 1):
        self.store = store
        self.metrics = metrics
        self.radius = radius

    def perceive(self, agent_id: str) -> Optional[Observation]:
        return engine.perceive(self.store, agent_id, radius=self.radius, metrics=self.metrics)

    def move(self, agent_id: str, origin: Coord, target: Coord,
             versions: dict[Coord, int]) -> CommitResult:
        return engine.apply_move(self.store, agent_id, origin, target, versions,
                                 metrics=self.metrics)

    def push(self, agent_id: str, agent_cell: Coord, box_cell: Coord, dest: Coord,
             box_id: str, versions: dict[Coord, int]) -> CommitResult:
        return engine.apply_push(self.store, agent_id, agent_cell, box_cell, dest,
                                 box_id, versions, metrics=self.metrics)
