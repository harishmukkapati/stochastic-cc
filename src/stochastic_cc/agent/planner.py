"""Planners: the (expensive, stochastic) oracle that turns perception into a plan.

The agent loop is written against the ``Planner`` protocol so the deterministic
``MockPlanner`` (free, for testing the whole loop) and a future LLM planner are
interchangeable.

A plan is a *ranked list of candidate next-cells* toward the goal. The top
candidate is the primary move; the remainder enable **semantic repair** -- on a
conflict the agent can fall back to a lower-ranked candidate WITHOUT paying for a
new oracle call. The fraction of conflicts resolved this way is exactly ``q``.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Protocol

from ..core.engine import Observation
from ..core.types import Coord

_NEIGHBORS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass
class PlanResult:
    candidates: list[Coord]      # ranked next-cell options (best first)
    latency_s: float = 0.0       # simulated/real oracle latency
    tokens: int = 0              # simulated/real token cost
    kind: str = "move"


class Planner(Protocol):
    def plan(self, obs: Observation, goal: Coord) -> PlanResult: ...


class MockPlanner:
    """Deterministic shortest-path planner over the static grid.

    Knows the static map (dimensions + walls) but only the *dynamic* occupancy it
    can perceive, so genuine TOCTOU conflicts still arise under concurrency. An
    optional ``plan_latency_s`` widens the think window (to study q vs. latency)
    without any real model.
    """

    def __init__(self, width: int, height: int, walls=(), *,
                 plan_latency_s: float = 0.0, tokens: int = 1):
        self.width = width
        self.height = height
        self.walls = set(walls)
        self.plan_latency_s = plan_latency_s
        self.tokens = tokens
        self._dist_cache: dict[Coord, dict[Coord, int]] = {}

    def _dist_field(self, goal: Coord) -> dict[Coord, int]:
        """BFS distance from every reachable cell to ``goal`` (static walls only)."""
        cached = self._dist_cache.get(goal)
        if cached is not None:
            return cached
        dist: dict[Coord, int] = {goal: 0}
        q: deque[Coord] = deque([goal])
        while q:
            cx, cy = q.popleft()
            for dx, dy in _NEIGHBORS:
                nx, ny = cx + dx, cy + dy
                nc = (nx, ny)
                if not (0 <= nx < self.width and 0 <= ny < self.height):
                    continue
                if nc in self.walls or nc in dist:
                    continue
                dist[nc] = dist[(cx, cy)] + 1
                q.append(nc)
        self._dist_cache[goal] = dist
        return dist

    def plan(self, obs: Observation, goal: Coord) -> PlanResult:
        if self.plan_latency_s:
            time.sleep(self.plan_latency_s)
        dist = self._dist_field(goal)
        px, py = obs.position
        candidates = []
        for dx, dy in _NEIGHBORS:
            nc = (px + dx, py + dy)
            if nc not in dist:           # off-grid, wall, or unreachable
                continue
            if not obs.is_free(nc):      # currently occupied (per perception)
                continue
            candidates.append(nc)
        candidates.sort(key=lambda c: dist[c])  # closest-to-goal first (deterministic)
        return PlanResult(candidates=candidates, latency_s=self.plan_latency_s,
                          tokens=self.tokens)
