"""Event-driven Monte Carlo simulator.

Unlike ``analytic.py`` (which assumes a contention intensity ``rho``), here
contention and Time-of-Check-to-Time-of-Use (TOCTOU) conflicts *emerge* from the
agent dynamics: agents read a target cell as free, spend a stochastic planning
latency at the oracle, and may find the cell taken by a peer at commit time. A
slower oracle widens the TOCTOU window and produces more aborts on its own.

This corroborates the closed-form model: we recover an *effective* contention
``rho_eff = -ln(p_measured)`` from the measured first-attempt success rate and
plot simulated cost against the analytic curve.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field

import numpy as np

from .analytic import Config, costs

ACT = 0      # start (or restart) an action: perceive + plan (pays the oracle)
COMMIT = 1   # planning finished, attempt the commit

FRESH = -1   # agent_target sentinel: no active task
OPEN = -2    # agent_target sentinel: active task awaiting a fresh target + replan


@dataclass
class Metrics:
    completed: int = 0
    oracle_calls: int = 0
    first_attempts: int = 0
    first_success: int = 0
    task_latencies: list[float] = field(default_factory=list)

    def finalize(self, cfg: Config) -> dict[str, float]:
        completed = max(self.completed, 1)
        p_measured = self.first_success / max(self.first_attempts, 1)
        p_measured = min(max(p_measured, 1e-4), 1 - 1e-9)
        mean_lat = float(np.mean(self.task_latencies)) if self.task_latencies else 0.0
        oracle_per_task = self.oracle_calls / completed
        dollars_per_task = oracle_per_task * cfg.dollars_per_oracle_call
        return {
            "completed": self.completed,
            "p_measured": p_measured,
            "rho_eff": -math.log(p_measured),
            "oracle_per_task": oracle_per_task,
            "mean_latency": mean_lat,
            "dollars_per_task": dollars_per_task,
            "combined_per_task": dollars_per_task + cfg.alpha * mean_lat,
        }


def run_sim(
    cfg: Config,
    n_agents: int,
    n_cells: int,
    policy: str,
    n_tasks: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Simulate ``n_agents`` contending for ``n_cells`` under ``policy``.

    Contention rises as ``n_agents / n_cells`` approaches 1.
    """
    if n_cells <= n_agents:
        raise ValueError("n_cells must exceed n_agents (need free cells)")

    rnd = random.Random(seed)
    occupant = [-1] * n_cells           # cell -> agent id, or -1 if free
    reserved = [-1] * n_cells           # cell -> agent id holding a reservation, or -1
    agent_cell = list(range(n_agents))  # agents start on distinct cells
    for a in range(n_agents):
        occupant[a] = a
    agent_target = [FRESH] * n_agents
    action_start = [0.0] * n_agents     # time the current *task* began
    agent_first = [True] * n_agents     # is the next commit the task's first attempt?
    agent_mode = ["optimistic_repair"] * n_agents  # used only by cost_aware

    m = Metrics()
    backoff_mean = cfg.L
    phat_success = 1.0  # EWMA of first-attempt success prob (cost_aware estimator)
    ewma = 0.05

    heap: list[tuple[float, int, int, int]] = []
    seq = 0
    for a in range(n_agents):
        heapq.heappush(heap, (rnd.uniform(0, cfg.L), seq, a, ACT)); seq += 1

    def free_cells(exclude: int) -> list[int]:
        return [c for c in range(n_cells)
                if occupant[c] == -1 and reserved[c] == -1 and c != exclude]

    def choose_mode_cost_aware() -> str:
        rho_est = -math.log(min(max(phat_success, 1e-4), 1 - 1e-9))
        c = costs(cfg, np.array([rho_est]))
        return ("optimistic_repair"
                if c["optimistic_repair"][0] <= c["pessimistic_reserve"][0]
                else "pessimistic_reserve")

    max_events = n_tasks * 200 + 10_000
    events = 0

    while m.completed < n_tasks and heap and events < max_events:
        events += 1
        t, _, a, kind = heapq.heappop(heap)
        eff_policy = agent_mode[a] if policy == "cost_aware" else policy

        if kind == ACT:
            if agent_target[a] == FRESH:  # a brand-new task
                action_start[a] = t
                agent_first[a] = True
                if policy == "cost_aware":
                    agent_mode[a] = choose_mode_cost_aware()
                    eff_policy = agent_mode[a]

            options = free_cells(exclude=agent_cell[a])
            if not options:
                heapq.heappush(heap, (t + rnd.expovariate(1 / backoff_mean), seq, a, ACT)); seq += 1
                continue
            target = rnd.choice(options)

            if eff_policy == "pessimistic_reserve":
                # reserve BEFORE planning; if we cannot, back off (no oracle wasted)
                reserved[target] = a
                agent_target[a] = target
                m.oracle_calls += 1
                plan_done = t + rnd.expovariate(1 / cfg.L) + cfg.reserve_overhead
                heapq.heappush(heap, (plan_done, seq, a, COMMIT)); seq += 1
            else:
                # optimistic: perceive free, plan, hope it is still free at commit
                agent_target[a] = target
                m.oracle_calls += 1
                heapq.heappush(heap, (t + rnd.expovariate(1 / cfg.L), seq, a, COMMIT)); seq += 1

        else:  # COMMIT
            target = agent_target[a]

            if eff_policy == "pessimistic_reserve":
                success = True  # we hold the reservation
            else:
                success = occupant[target] == -1 and reserved[target] == -1

            if agent_first[a]:
                m.first_attempts += 1
                if success:
                    m.first_success += 1
                agent_first[a] = False
            phat_success = (1 - ewma) * phat_success + ewma * (1.0 if success else 0.0)

            if success:
                occupant[agent_cell[a]] = -1
                if reserved[target] == a:
                    reserved[target] = -1
                occupant[target] = a
                agent_cell[a] = target
                m.completed += 1
                m.task_latencies.append(t - action_start[a])
                agent_target[a] = FRESH
                heapq.heappush(heap, (t, seq, a, ACT)); seq += 1
            else:
                # optimistic conflict: repair cheaply, else replan (pays oracle)
                if eff_policy == "optimistic_repair" and rnd.random() < cfg.q:
                    opts = free_cells(exclude=agent_cell[a])
                    if opts:
                        agent_target[a] = rnd.choice(opts)
                        heapq.heappush(heap, (t + cfg.eps, seq, a, COMMIT)); seq += 1
                    else:
                        agent_target[a] = OPEN
                        heapq.heappush(heap, (t + cfg.eps, seq, a, ACT)); seq += 1
                else:
                    agent_target[a] = OPEN
                    heapq.heappush(heap, (t, seq, a, ACT)); seq += 1

    return m.finalize(cfg)


def sweep(
    cfg: Config,
    contention_levels: list[float],
    policies: tuple[str, ...],
    n_cells: int = 50,
    n_tasks: int = 1500,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, list[dict[str, float]]]:
    """For each contention level (agents/cells ratio) run every policy.

    Returns ``{policy: [metrics_per_level...]}`` with metrics averaged over seeds.
    The x-coordinate (effective contention) is taken from the optimistic_replan
    run at each level so all policies share a comparable contention axis.
    """
    results: dict[str, list[dict[str, float]]] = {p: [] for p in policies}
    for ratio in contention_levels:
        n_agents = max(2, int(round(ratio * n_cells)))
        n_agents = min(n_agents, n_cells - 1)
        for p in policies:
            runs = [run_sim(cfg, n_agents, n_cells, p, n_tasks=n_tasks, seed=s) for s in seeds]
            avg = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            avg.update({f"{k}_std": float(np.std([r[k] for r in runs])) for k in runs[0]})
            avg["n_agents"] = n_agents
            results[p].append(avg)
    return results
