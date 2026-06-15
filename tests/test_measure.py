"""Fast smoke test for the measurement harness (tiny mock sweep)."""

from stochastic_cc.measure import Condition, mock_factory, run_condition, sweep


def test_run_condition_aggregates_and_is_safe():
    cond = Condition(mode="bottleneck", n_agents=3, policy="repair",
                     width=6, height=6, max_steps=60)
    row = run_condition(cond, seeds=[0, 1], planner_factory=mock_factory(plan_latency_s=0.0))
    # aggregation keys present
    for key in ("oracle_calls_mean", "oracle_calls_std", "reached_frac_mean", "collisions"):
        assert key in row
    assert row["collisions"] == 0                 # CAC guarantee
    assert row["n_agents"] == 3 and row["policy"] == "repair"
    if row["q_mean"] is not None:
        assert 0.0 <= row["q_mean"] <= 1.0


def test_sweep_covers_grid():
    rows = sweep(modes=["scatter"], agent_counts=[2, 3], policies=["replan", "repair"],
                 seeds=[0], planner_factory=mock_factory(plan_latency_s=0.0),
                 width=6, height=6, max_steps=50)
    assert len(rows) == 4                          # 1 mode x 2 agent-counts x 2 policies
    assert all(r["collisions"] == 0 for r in rows)
    assert {r["policy"] for r in rows} == {"replan", "repair"}
