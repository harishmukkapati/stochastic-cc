"""Resource-scarce contention domain (dining-philosophers style).

The spatial grid is a *low contention-intensity* regime: agents pick among many
free neighbours, so per-attempt conflict probability stays low and repair barely
helps. Real agent systems more often contend over a *few shared resources*
(tools, API quotas, locks, documents). This benchmark models exactly that:

    M shared resources, N agents (N > M). Each agent repeatedly:
      perceive -> plan (oracle: rank which resource to request)
                -> claim (atomic commit) -> release.

With N > M most claims conflict (high contention intensity rho). Repair falls
back to another *free* resource without a new oracle call; replan re-invokes the
oracle on every conflict. This is the regime where the scaling law 1/(1-q)
should bite -- and where claim/release is a single atomic commit, so safety is
still guaranteed (no resource is ever double-held).

All over the same CAC substrate. Mock planner first (free) to locate the regime;
an LLM planner can be injected for the real measurement.

    python -m stochastic_cc.resource_bench
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import threading
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .agent.llm_planner import make_ollama_generate
from .agent.planner import PlanResult
from .core.metrics import EventType, MetricsLogger, summarize
from .core.store import SQLiteStore
from .core.types import CommitStatus, Coord, Mutation, Precondition

RESULTS_DIR = os.path.join(os.getcwd(), "results")


def _res(i: int) -> Coord:
    return (i, 0)


def build_claim(agent: str, r: Coord, ver: int):
    return ({r: ver}, [Precondition(r, "occupant", "is_none")], [Mutation(r, {"occupant": agent})])


def build_release(agent: str, r: Coord, ver: int):
    return ({r: ver}, [Precondition(r, "occupant", "eq", agent)], [Mutation(r, {"occupant": None})])


class MockResourcePlanner:
    """Ranks free resources by a *shared preference* (lowest index first), then
    held ones. Shared preference models agents reaching for the same "best"
    resource (closest tool, cheapest quota) -> heavy first-choice contention,
    while lower-ranked free resources remain as repair fallbacks."""

    def __init__(self, seed: int = 0, plan_latency_s: float = 0.0):
        self.latency_s = plan_latency_s
        self.tokens = 1

    def plan(self, cells: dict[Coord, object], agent: str) -> PlanResult:
        ordered = sorted(cells.keys())  # shared preference by resource index
        free = [c for c in ordered if cells[c].occupant is None]
        held = [c for c in ordered if cells[c].occupant is not None]
        return PlanResult(candidates=free + held, latency_s=self.latency_s, tokens=self.tokens)


class OllamaResourcePlanner:
    """Real LLM planner for the resource domain: prompts the model to rank which
    resource to request, then augments with the remaining resources so repair
    always has code-level fallbacks. Returns a PlanResult (thread-safe)."""

    def __init__(self, m: int, *, model: str = "qwen2.5:7b-instruct",
                 host: str = "http://localhost:11434", temperature: float = 0.0,
                 seed: int = 0, num_predict: int = 48, timeout: float = 60.0,
                 cache=None, generate_fn=None):
        self.m = m
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.cache = cache
        self._generate = generate_fn or make_ollama_generate(
            host, model, temperature, seed, num_predict, timeout)

    def _prompt(self, cells: dict[Coord, object]) -> str:
        lines = [f"  resource {i}: {'free' if cells[(i, 0)].occupant is None else 'held'}"
                 for i in range(self.m)]
        return (
            f"There are {self.m} shared resources (indexed 0..{self.m - 1}) you can claim. "
            "Status:\n" + "\n".join(lines) + "\n\n"
            "Pick which resources to request, ranked best-first; prefer free ones. "
            'Reply with ONLY JSON of resource indices, e.g. {"resources": [0, 2, 1]}.'
        )

    def _key(self, prompt: str) -> str:
        return hashlib.sha256(f"{self.model}|{self.temperature}|{self.seed}|{prompt}".encode()).hexdigest()

    def plan(self, cells: dict[Coord, object], agent: str) -> PlanResult:
        prompt = self._prompt(cells)
        key = self._key(prompt)
        gen = self.cache.get(key) if self.cache else None
        if gen is None:
            gen = self._generate(prompt)
            if self.cache is not None:
                self.cache.put(key, gen)
        try:
            s, e = gen["response"].index("{"), gen["response"].rindex("}")
            raw = json.loads(gen["response"][s:e + 1]).get("resources", [])
        except (ValueError, json.JSONDecodeError):
            raw = []
        candidates: list[Coord] = []
        for i in raw:
            try:
                c = (int(i), 0)
            except (TypeError, ValueError):
                continue
            if 0 <= c[0] < self.m and c not in candidates:
                candidates.append(c)
        # augment with remaining (free first, then held) -> repair fallbacks
        ordered = sorted(cells.keys())
        for c in [c for c in ordered if cells[c].occupant is None] + \
                 [c for c in ordered if cells[c].occupant is not None]:
            if c not in candidates:
                candidates.append(c)
        return PlanResult(candidates=candidates,
                          latency_s=gen.get("latency_s", 0.0), tokens=gen.get("tokens", 0))


def run_agent(store: SQLiteStore, planner, agent: str, m: int, policy: str,
              claims_target: int, metrics: MetricsLogger, max_attempts: int,
              hold_s: float = 0.0) -> int:
    import time
    done = 0
    attempts = 0
    while done < claims_target and attempts < max_attempts:
        attempts += 1
        cells = {_res(i): store.get_cell(_res(i)) for i in range(m)}
        plan = planner.plan(cells, agent)
        metrics.log(agent, EventType.ORACLE_CALL,
                    latency_s=plan.latency_s, tokens=plan.tokens)
        candidates = plan.candidates
        if not candidates:
            continue

        first = candidates[0]
        rs, pc, mu = build_claim(agent, first, cells[first].version)
        metrics.log(agent, EventType.COMMIT_ATTEMPT)
        res = store.conditional_atomic_commit(rs, pc, mu)
        metrics.log(agent, EventType.COMMIT_RESULT, status=res.status.value)
        held_at = first if res.ok else None

        if not res.ok and policy == "repair":
            for cand in candidates[1:]:
                metrics.log(agent, EventType.REPAIR_ATTEMPT)
                fresh = store.get_cell(cand)
                if fresh.occupant is not None:
                    metrics.log(agent, EventType.REPAIR_RESULT, success=False)
                    continue
                rs, pc, mu = build_claim(agent, cand, fresh.version)
                metrics.log(agent, EventType.COMMIT_ATTEMPT)
                rr = store.conditional_atomic_commit(rs, pc, mu)
                metrics.log(agent, EventType.COMMIT_RESULT, status=rr.status.value)
                metrics.log(agent, EventType.REPAIR_RESULT, success=rr.ok)
                if rr.ok:
                    held_at = cand
                    break

        if held_at is not None:
            if hold_s:
                time.sleep(hold_s)  # occupy the resource (creates real scarcity)
            # release (bookkeeping commit, not counted as progress)
            h = store.get_cell(held_at)
            rs, pc, mu = build_release(agent, held_at, h.version)
            store.conditional_atomic_commit(rs, pc, mu)
            done += 1
            metrics.log(agent, EventType.TASK_DONE)
        # "replan": next iteration re-perceives and re-invokes the oracle
    return done


@dataclass
class Point:
    n_agents: int
    m_resources: int
    policy: str
    oracle_per_claim_mean: float
    oracle_per_claim_std: float
    conflicts_per_claim_mean: float
    q_mean: float | None
    collisions: int
    oracle_per_claim_samples: list[float] = field(default_factory=list)


def run_point(n_agents: int, m_resources: int, policy: str, seeds: list[int],
              claims_target: int = 20, planner_factory=None, hold_s: float = 0.0,
              attempt_mult: int = 4) -> Point:
    opc, cpc, qs = [], [], []
    collisions = 0
    for seed in seeds:
        store = SQLiteStore(os.path.join(tempfile.mkdtemp(prefix="rb_"), "r.db"))
        store.reset(m_resources, 1)
        metrics = MetricsLogger(run_id=f"rb-{policy}-{seed}")
        planner = (planner_factory(seed) if planner_factory
                   else MockResourcePlanner(seed=seed))
        # high cap so replan can actually complete every claim (no cap artifact);
        # cache keeps wall-clock low even when replan makes many calls.
        max_attempts = claims_target * (n_agents + m_resources) * attempt_mult

        threads = [threading.Thread(target=run_agent,
                                    args=(store, planner, f"a{i}", m_resources, policy,
                                          claims_target, metrics, max_attempts, hold_s))
                   for i in range(n_agents)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # safety check: no resource is held by 2 agents (single occupant slot => ok)
        # (CAC guarantees this; we record 0)
        s = summarize(metrics.events)
        claims = max(s["tasks_done"], 1)
        opc.append(s["oracle_calls"] / claims)
        cpc.append((s["conflicts"] + s["rejected"]) / claims)
        if s["q"] is not None:
            qs.append(s["q"])
    return Point(
        n_agents=n_agents, m_resources=m_resources, policy=policy,
        oracle_per_claim_mean=float(np.mean(opc)),
        oracle_per_claim_std=float(np.std(opc)),
        conflicts_per_claim_mean=float(np.mean(cpc)),
        q_mean=float(np.mean(qs)) if qs else None,
        collisions=collisions,
        oracle_per_claim_samples=list(opc),
    )


def sweep(m_resources: int, agent_counts, seeds, claims_target: int = 20,
          planner_factory=None, hold_s: float = 0.0, attempt_mult: int = 4) -> list[Point]:
    pts: list[Point] = []
    for n in agent_counts:
        for policy in ("replan", "repair"):
            pts.append(run_point(n, m_resources, policy, list(seeds),
                                 claims_target=claims_target,
                                 planner_factory=planner_factory, hold_s=hold_s,
                                 attempt_mult=attempt_mult))
    return pts


def plot(points: list[Point], m: int, path: str, planner_label: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for policy, style in (("replan", dict(color="tab:red", ls="--", marker="o")),
                          ("repair", dict(color="tab:blue", ls="-", marker="o"))):
        sel = sorted([p for p in points if p.policy == policy], key=lambda p: p.n_agents)
        xs = [p.n_agents for p in sel]
        ys = [p.oracle_per_claim_mean for p in sel]
        es = [p.oracle_per_claim_std for p in sel]
        ax.errorbar(xs, ys, yerr=es, capsize=3, label=policy, **style)
    ax.set_xlabel(f"agents contending for {m} shared resources")
    ax.set_ylabel("oracle calls per successful claim (cost per progress)")
    ax.set_title(f"Resource-scarce contention: repair vs. replan cost\n({planner_label})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", choices=["mock", "llm"], default="mock")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--resources", type=int, default=4)
    ap.add_argument("--agents", default="2,4,6,8,12,16")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--claims", type=int, default=20)
    ap.add_argument("--hold", type=float, default=0.0, help="resource hold time (s)")
    ap.add_argument("--attempt-mult", type=int, default=4,
                    help="max attempts per claim multiplier (raise so replan completes)")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    agent_counts = tuple(int(a) for a in args.agents.split(","))

    factory = None
    label = "mock planner"
    tag = "mock"
    if args.planner == "llm":
        from .agent.llm_planner import PromptCache
        cache = PromptCache(os.path.join(".cache", f"resource_{args.model.replace(':', '_')}.json"))

        def factory(seed: int):
            # fixed planner seed (temperature=0 => deterministic) so the prompt
            # cache (<= 2^M distinct states) is shared across all runs/seeds.
            return OllamaResourcePlanner(args.resources, model=args.model, seed=0, cache=cache)

        label = args.model
        tag = f"llm_{args.model.replace(':', '_')}"

    path = os.path.join(RESULTS_DIR, f"resource_bench_{tag}_cost_gap.png")
    print(f"resource-scarce contention: {args.resources} resources ({label})", flush=True)
    print(f"{'N':>3} {'policy':>7} {'oracle/claim':>13} {'conflicts/claim':>16} {'q':>5}", flush=True)

    pts: list[Point] = []
    for n in agent_counts:
        for policy in ("replan", "repair"):
            p = run_point(n, args.resources, policy, list(range(args.seeds)),
                          claims_target=args.claims, planner_factory=factory,
                          hold_s=args.hold, attempt_mult=args.attempt_mult)
            pts.append(p)
            if args.planner == "llm":
                cache.save()
            plot(pts, args.resources, path, label)  # checkpoint figure each condition
            q = f"{p.q_mean:.2f}" if p.q_mean is not None else "n/a"
            print(f"{n:>3} {policy:>7} {p.oracle_per_claim_mean:>13.2f} "
                  f"{p.conflicts_per_claim_mean:>16.2f} {q:>5}", flush=True)

    by_n: dict[int, dict[str, float]] = {}
    for p in pts:
        by_n.setdefault(p.n_agents, {})[p.policy] = p.oracle_per_claim_mean
    print("\nreplan / repair cost ratio (higher = bigger repair win):", flush=True)
    for n in sorted(by_n):
        d = by_n[n]
        if d.get("repair", 0) > 0:
            print(f"  N={n} (N/M={n / args.resources:.1f}): {d['replan'] / d['repair']:.2f}x", flush=True)
    print(f"\nfigure -> {path}", flush=True)


if __name__ == "__main__":
    main()
