"""The blind-operator execution loop and a multi-agent scenario runner.

Each agent runs Perceive -> Plan -> Act -> Reconcile. The Reconcile step is the
pluggable policy:

  * "replan" : on conflict, do nothing special; the next iteration re-invokes the
               oracle (expensive). This is the baseline.
  * "repair" : on conflict, fall back to lower-ranked candidates from the SAME
               plan, WITHOUT a new oracle call. Each fallback is a REPAIR_ATTEMPT;
               its success feeds the measured ``q``.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from ..core.metrics import EventType, MetricsLogger, summarize
from ..core.store import SQLiteStore
from ..env.scenario import Scenario, apply_scenario, is_complete
from .client import EnvClient, LocalClient
from .planner import MockPlanner, Planner

POLICIES = ("replan", "repair")


def run_agent(client: EnvClient, planner: Planner, agent_id: str, goal,
              policy: str = "repair", max_steps: int = 300,
              metrics: Optional[MetricsLogger] = None) -> bool:
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    start = time.time()
    reached = False

    for _ in range(max_steps):
        obs = client.perceive(agent_id)
        if obs is None:
            break
        if obs.position == goal:
            reached = True
            break

        plan = planner.plan(obs, goal)  # the oracle call
        if metrics:
            metrics.log(agent_id, EventType.ORACLE_CALL,
                        latency_s=plan.latency_s, tokens=plan.tokens)
        if not plan.candidates:
            continue

        origin = obs.position
        first = plan.candidates[0]
        r = client.move(agent_id, origin, first,
                        {origin: obs.version(origin), first: obs.version(first)})
        if r.ok:
            continue

        # conflict/reject -> reconcile
        if policy == "repair":
            for cand in plan.candidates[1:]:
                if metrics:
                    metrics.log(agent_id, EventType.REPAIR_ATTEMPT)
                fresh = client.perceive(agent_id)
                if fresh is None or fresh.position != origin or not fresh.is_free(cand):
                    if metrics:
                        metrics.log(agent_id, EventType.REPAIR_RESULT, success=False)
                    continue
                rr = client.move(agent_id, origin, cand,
                                 {origin: fresh.version(origin), cand: fresh.version(cand)})
                if metrics:
                    metrics.log(agent_id, EventType.REPAIR_RESULT, success=rr.ok)
                if rr.ok:
                    break
        # "replan": the next iteration re-perceives and re-invokes the oracle

    if reached and metrics:
        metrics.log(agent_id, EventType.TASK_DONE, latency_s=time.time() - start)
    return reached


@dataclass
class RunResult:
    completed: bool                       # whole-task completion (is_complete)
    reached: dict[str, bool]              # per-agent goal reached
    summary: dict                         # metrics summary (includes q)
    scenario: Scenario


def run_scenario(store: SQLiteStore, scenario: Scenario, *, policy: str = "repair",
                 planner: Optional[Planner] = None, plan_latency_s: float = 0.0,
                 radius: int = 1, max_steps: int = 300, tokens: int = 1,
                 metrics: Optional[MetricsLogger] = None) -> RunResult:
    if scenario.is_push_task:
        raise NotImplementedError("planners handle reach tasks; push agents come later")

    apply_scenario(store, scenario)
    metrics = metrics or MetricsLogger(run_id=f"{scenario.mode}-{policy}")
    if planner is None:
        planner = MockPlanner(scenario.width, scenario.height, scenario.walls,
                              plan_latency_s=plan_latency_s, tokens=tokens)
    client = LocalClient(store, metrics, radius=radius)

    reached: dict[str, bool] = {}
    lock = threading.Lock()

    def worker(aid: str):
        ok = run_agent(client, planner, aid, scenario.goals[aid],
                       policy=policy, max_steps=max_steps, metrics=metrics)
        with lock:
            reached[aid] = ok

    threads = [threading.Thread(target=worker, args=(aid,)) for aid in scenario.agents]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    return RunResult(
        completed=is_complete(store, scenario),
        reached=reached,
        summary=summarize(metrics.events),
        scenario=scenario,
    )
