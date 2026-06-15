"""Fast smoke test for the contention microbenchmark."""

from stochastic_cc.microbench import density_sweep, run_point


def test_run_point_reports_cost_per_progress():
    p = run_point(width=4, height=4, n_agents=6, policy="repair",
                  seeds=[0, 1], max_steps=40, plan_latency_s=0.0)
    assert p.collisions == 0
    assert p.oracle_per_commit_mean >= 1.0      # at least one plan per committed move
    assert p.policy == "repair"


def test_density_sweep_covers_both_policies():
    pts = density_sweep(width=4, height=4, agent_counts=(4, 8), seeds=range(2),
                        max_steps=40, plan_latency_s=0.0)
    assert {p.policy for p in pts} == {"replan", "repair"}
    assert all(p.collisions == 0 for p in pts)
