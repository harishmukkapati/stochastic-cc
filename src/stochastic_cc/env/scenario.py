"""Seeded scenario generation for the MAPF-style testbed.

A scenario is a fully reproducible description of a contended task: where agents
start, where they (or their boxes) must end up, and any walls. Contention is the
independent variable of the whole study, so it is controllable two ways:

  * density  -- more agents on a fixed grid (the `n_agents` knob), and
  * structure -- the `mode` knob:
      - "scatter"    : random starts/goals (contention ~ density)
      - "crossing"   : starts and goals on opposite edges, mirrored rows, so
                       shortest paths are forced to intersect in the middle
      - "bottleneck" : a wall wall splits the grid with a single gap that all
                       agents must funnel through (maximally contended)

Same seed + params => identical scenario, so runs are comparable and replayable.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..core.store import SQLiteStore
from ..core.types import Coord

MODES = ("scatter", "crossing", "bottleneck")


@dataclass
class Scenario:
    width: int
    height: int
    agents: dict[str, Coord]              # agent_id -> start cell
    goals: dict[str, Coord]               # agent_id -> goal cell (reach tasks)
    walls: tuple[Coord, ...] = ()
    boxes: dict[str, Coord] = field(default_factory=dict)       # box_id -> start
    box_goals: dict[str, Coord] = field(default_factory=dict)   # box_id -> goal
    seed: int = 0
    mode: str = "scatter"

    @property
    def is_push_task(self) -> bool:
        return bool(self.box_goals)

    def to_dict(self) -> dict:
        def cmap(d):
            return {k: list(v) for k, v in d.items()}
        return {
            "width": self.width, "height": self.height,
            "agents": cmap(self.agents), "goals": cmap(self.goals),
            "walls": [list(w) for w in self.walls],
            "boxes": cmap(self.boxes), "box_goals": cmap(self.box_goals),
            "seed": self.seed, "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        def cmap(m):
            return {k: tuple(v) for k, v in m.items()}
        return cls(
            width=d["width"], height=d["height"],
            agents=cmap(d["agents"]), goals=cmap(d["goals"]),
            walls=tuple(tuple(w) for w in d.get("walls", [])),
            boxes=cmap(d.get("boxes", {})), box_goals=cmap(d.get("box_goals", {})),
            seed=d.get("seed", 0), mode=d.get("mode", "scatter"),
        )


def generate(
    seed: int,
    width: int = 10,
    height: int = 10,
    n_agents: int = 4,
    mode: str = "scatter",
    with_boxes: bool = False,
) -> Scenario:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    rng = random.Random(seed)
    if mode == "scatter":
        sc = _scatter(rng, width, height, n_agents)
    elif mode == "crossing":
        sc = _crossing(rng, width, height, n_agents)
    else:
        sc = _bottleneck(rng, width, height, n_agents)
    sc.seed, sc.mode = seed, mode
    if with_boxes:
        _add_boxes(rng, sc)
    return sc


def _scatter(rng: random.Random, w: int, h: int, n: int) -> Scenario:
    all_cells = [(x, y) for x in range(w) for y in range(h)]
    if n > len(all_cells):
        raise ValueError("n_agents exceeds grid cells")
    # starts must be distinct (one agent per cell); goals are sampled
    # independently (a goal may coincide with a start) so density can go high.
    starts = rng.sample(all_cells, n)
    goals = rng.sample(all_cells, n)
    agents = {f"agent_{i}": starts[i] for i in range(n)}
    goal_map = {f"agent_{i}": goals[i] for i in range(n)}
    return Scenario(w, h, agents, goal_map)


def _crossing(rng: random.Random, w: int, h: int, n: int) -> Scenario:
    if n > h:
        raise ValueError("crossing mode needs n_agents <= height")
    rows = rng.sample(range(h), n)
    agents, goals = {}, {}
    for i, r in enumerate(rows):
        agents[f"agent_{i}"] = (0, r)
        goals[f"agent_{i}"] = (w - 1, h - 1 - r)  # mirrored row => paths cross
    return Scenario(w, h, agents, goals)


def _bottleneck(rng: random.Random, w: int, h: int, n: int) -> Scenario:
    wall_x = w // 2
    gap_y = h // 2
    walls = tuple((wall_x, y) for y in range(h) if y != gap_y)
    left = [(x, y) for x in range(wall_x) for y in range(h)]
    right = [(x, y) for x in range(wall_x + 1, w) for y in range(h)]
    if n > len(left) or n > len(right):
        raise ValueError("grid too small for bottleneck with this n_agents")
    starts = rng.sample(left, n)
    goals = rng.sample(right, n)
    agents = {f"agent_{i}": starts[i] for i in range(n)}
    goal_map = {f"agent_{i}": goals[i] for i in range(n)}
    return Scenario(w, h, agents, goal_map, walls=walls)


def _add_boxes(rng: random.Random, sc: Scenario) -> None:
    """Give each agent a box adjacent to its start, with the agent's goal as the
    box's destination (a push task). Best-effort; skips agents with no free
    adjacent cell."""
    occupied = set(sc.agents.values()) | set(sc.walls)
    for i, (aid, start) in enumerate(sc.agents.items()):
        sx, sy = start
        neighbors = [(sx + dx, sy + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        free = [c for c in neighbors
                if 0 <= c[0] < sc.width and 0 <= c[1] < sc.height and c not in occupied]
        if not free:
            continue
        box_cell = rng.choice(free)
        box_id = f"box_{i}"
        sc.boxes[box_id] = box_cell
        sc.box_goals[box_id] = sc.goals[aid]
        occupied.add(box_cell)


def apply_scenario(store: SQLiteStore, sc: Scenario) -> None:
    """Reset the store to this scenario's initial state."""
    store.reset(sc.width, sc.height)
    for wall in sc.walls:
        store.set_cell(wall, terrain="wall")
    for aid, cell in sc.agents.items():
        store.set_cell(cell, occupant=aid)
    for bid, cell in sc.boxes.items():
        store.set_cell(cell, obj=bid)


def is_complete(store: SQLiteStore, sc: Scenario) -> bool:
    """Has the task been solved in the current store state?"""
    if sc.is_push_task:
        return all(store.get_cell(goal).obj == bid for bid, goal in sc.box_goals.items())
    return all(store.get_cell(goal).occupant == aid for aid, goal in sc.goals.items())
