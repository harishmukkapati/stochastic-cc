"""Smoke tests for the resource-scarce contention benchmark."""

from stochastic_cc.resource_bench import run_point, sweep


def test_run_point_makes_progress_and_is_safe():
    p = run_point(n_agents=6, m_resources=3, policy="repair", seeds=[0, 1],
                  claims_target=8)
    assert p.collisions == 0
    assert p.oracle_per_claim_mean >= 1.0
    if p.q_mean is not None:
        assert 0.0 <= p.q_mean <= 1.0


def test_sweep_covers_policies():
    pts = sweep(m_resources=3, agent_counts=(4, 8), seeds=range(2), claims_target=6)
    assert {p.policy for p in pts} == {"replan", "repair"}
    assert all(p.collisions == 0 for p in pts)
