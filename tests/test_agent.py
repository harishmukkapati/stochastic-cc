"""End-to-end tests for the blind-operator agent loop (mock planner, no LLM)."""

from stochastic_cc.agent.loop import run_scenario
from stochastic_cc.agent.planner import MockPlanner
from stochastic_cc.core.engine import Observation
from stochastic_cc.core.store import SQLiteStore
from stochastic_cc.core.types import Cell
from stochastic_cc.env.scenario import Scenario, generate


def make_store(tmp_path):
    return SQLiteStore(str(tmp_path / "a.db"))


def _no_double_occupancy(store, sc):
    occ = [store.get_cell((x, y)).occupant
           for x in range(sc.width) for y in range(sc.height)]
    present = [o for o in occ if o is not None]
    return len(present) == len(set(present))


def test_single_agent_reaches_goal_no_contention(tmp_path):
    store = make_store(tmp_path)
    sc = Scenario(width=6, height=1, agents={"agent_0": (0, 0)}, goals={"agent_0": (5, 0)})
    res = run_scenario(store, sc, policy="repair", max_steps=50)
    assert res.completed
    assert res.reached["agent_0"]
    # straight corridor, no contention => no repairs needed
    assert res.summary["repair_attempts"] == 0
    assert res.summary["oracle_calls"] >= 5  # at least one plan per step toward goal


def test_planner_ranks_toward_goal():
    planner = MockPlanner(width=5, height=5, walls=[])
    cells = {(x, y): Cell(x, y, None, None, "floor", 0)
             for x in range(5) for y in range(5)}
    cells[(2, 2)] = Cell(2, 2, "A", None, "floor", 0)
    obs = Observation("A", (2, 2), cells)
    plan = planner.plan(obs, goal=(4, 2))
    assert plan.candidates[0] == (3, 2)  # the step that most reduces distance


def test_two_agents_independent_rows_complete(tmp_path):
    """Non-interacting agents: the greedy mock planner reliably completes."""
    store = make_store(tmp_path)
    sc = Scenario(width=8, height=3,
                  agents={"agent_0": (0, 0), "agent_1": (0, 2)},
                  goals={"agent_0": (7, 0), "agent_1": (7, 2)})
    res = run_scenario(store, sc, policy="repair", max_steps=100)
    assert res.completed
    assert all(res.reached.values())
    assert _no_double_occupancy(store, sc)


def test_contention_is_collision_free_and_measures_q(tmp_path):
    """Under a contended bottleneck, safety always holds and q is measurable.

    (The greedy mock planner is not a complete MAPF solver, so we assert safety +
    measurability + progress, not necessarily full task completion -- solving hard
    MAPF is the real planner's job, evaluated later.)
    """
    store = make_store(tmp_path)
    sc = generate(seed=3, width=8, height=8, n_agents=4, mode="bottleneck")
    res = run_scenario(store, sc, policy="repair", plan_latency_s=0.004, max_steps=400)
    s = res.summary
    assert _no_double_occupancy(store, sc)       # CAC guarantees this regardless
    assert s["repair_attempts"] > 0              # contention actually produced conflicts
    assert s["q"] is not None and 0.0 <= s["q"] <= 1.0
    assert sum(res.reached.values()) >= 1        # progress was made


def test_replan_policy_runs_safely_without_repairs(tmp_path):
    store = make_store(tmp_path)
    sc = generate(seed=1, width=8, height=8, n_agents=3, mode="crossing")
    res = run_scenario(store, sc, policy="replan", plan_latency_s=0.002, max_steps=200)
    assert _no_double_occupancy(store, sc)
    assert res.summary["repair_attempts"] == 0   # replan never repairs
    assert res.summary["oracle_calls"] > 0
