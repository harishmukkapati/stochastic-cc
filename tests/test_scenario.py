"""Tests for the seeded scenario generator and the testbed glue."""

import pytest

from stochastic_cc.core.store import SQLiteStore, build_move
from stochastic_cc.core.types import CommitStatus
from stochastic_cc.env.scenario import (
    Scenario,
    apply_scenario,
    generate,
    is_complete,
)


def make_store(tmp_path):
    return SQLiteStore(str(tmp_path / "s.db"))


@pytest.mark.parametrize("mode", ["scatter", "crossing", "bottleneck"])
def test_generation_is_deterministic(mode):
    a = generate(seed=7, width=10, height=10, n_agents=4, mode=mode)
    b = generate(seed=7, width=10, height=10, n_agents=4, mode=mode)
    assert a == b
    assert a.to_dict() == b.to_dict()


def test_different_seeds_differ():
    a = generate(seed=1, n_agents=5, mode="scatter")
    b = generate(seed=2, n_agents=5, mode="scatter")
    assert a.agents != b.agents


@pytest.mark.parametrize("mode", ["scatter", "crossing", "bottleneck"])
def test_no_overlaps_and_off_walls(mode):
    sc = generate(seed=3, width=10, height=10, n_agents=5, mode=mode)
    starts = list(sc.agents.values())
    assert len(starts) == len(set(starts))            # distinct starts
    wall_set = set(sc.walls)
    assert not (set(starts) & wall_set)               # no start on a wall
    assert not (set(sc.goals.values()) & wall_set)    # no goal on a wall


def test_roundtrip_serialization():
    sc = generate(seed=9, n_agents=3, mode="bottleneck", with_boxes=False)
    assert Scenario.from_dict(sc.to_dict()) == sc


def test_bottleneck_has_single_gap():
    w = h = 10
    sc = generate(seed=0, width=w, height=h, n_agents=3, mode="bottleneck")
    wall_x = w // 2
    wall_rows = {y for (x, y) in sc.walls if x == wall_x}
    assert len(wall_rows) == h - 1                     # exactly one gap in the wall column
    # all agents on the left of the wall, all goals on the right
    assert all(c[0] < wall_x for c in sc.agents.values())
    assert all(c[0] > wall_x for c in sc.goals.values())


def test_crossing_opposite_edges():
    sc = generate(seed=0, width=8, height=6, n_agents=3, mode="crossing")
    assert all(c[0] == 0 for c in sc.agents.values())          # start on left edge
    assert all(c[0] == 7 for c in sc.goals.values())           # goal on right edge


def test_apply_places_entities(tmp_path):
    store = make_store(tmp_path)
    sc = generate(seed=4, width=6, height=6, n_agents=3, mode="bottleneck")
    apply_scenario(store, sc)
    for aid, cell in sc.agents.items():
        assert store.find_agent(aid) == cell
    for wall in sc.walls:
        assert store.get_cell(wall).terrain == "wall"


def test_walls_block_movement(tmp_path):
    store = make_store(tmp_path)
    store.reset(3, 3)
    store.set_cell((0, 0), occupant="A")
    store.set_cell((0, 1), terrain="wall")
    versions = {(0, 0): store.get_cell((0, 0)).version,
                (0, 1): store.get_cell((0, 1)).version}
    rs, pc, mu = build_move("A", (0, 0), (0, 1), versions)
    r = store.conditional_atomic_commit(rs, pc, mu)
    assert r.status == CommitStatus.REJECTED
    assert store.get_cell((0, 0)).occupant == "A"  # didn't move into the wall


def test_is_complete_reach_task(tmp_path):
    store = make_store(tmp_path)
    sc = Scenario(width=4, height=1, agents={"agent_0": (0, 0)},
                  goals={"agent_0": (3, 0)})
    apply_scenario(store, sc)
    assert not is_complete(store, sc)
    # walk the agent to the goal
    for x in range(3):
        versions = {(x, 0): store.get_cell((x, 0)).version,
                    (x + 1, 0): store.get_cell((x + 1, 0)).version}
        rs, pc, mu = build_move("agent_0", (x, 0), (x + 1, 0), versions)
        assert store.conditional_atomic_commit(rs, pc, mu).status == CommitStatus.COMMITTED
    assert is_complete(store, sc)


def test_push_task_completion(tmp_path):
    store = make_store(tmp_path)
    sc = generate(seed=11, width=8, height=8, n_agents=2, mode="scatter", with_boxes=True)
    apply_scenario(store, sc)
    # boxes exist with goals, and task starts incomplete
    assert sc.is_push_task
    assert not is_complete(store, sc)
    # force-complete by placing each box on its goal directly (admin), then check
    for bid, goal in sc.box_goals.items():
        # clear the box's start, set it at the goal
        start = sc.boxes[bid]
        store.set_cell(start, obj=None)
        store.set_cell(goal, obj=bid)
    assert is_complete(store, sc)
