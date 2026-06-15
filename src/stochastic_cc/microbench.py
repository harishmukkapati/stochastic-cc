"""Controlled contention microbenchmark: isolate the repair-vs-replan cost gap.

The full scenarios couple two things: can the planner solve MAPF, and does
repair beat replan on cost? This microbenchmark removes the first confound by
packing many agents onto a small grid so that conflicts are *unavoidable*, and
by measuring the planner-skill-independent quantity:

    oracle calls per committed move  =  oracle_calls / committed

This is "cost per unit of progress". On a conflict, replan re-invokes the oracle;
repair falls back to a lower-ranked candidate in code (no oracle). So as
contention rises, replan's cost-per-progress should climb faster than repair's --
that gap is the core Paper-C signal, and it does not require any agent to finish.

Runs on the free MockPlanner, so it costs nothing and needs no GPU.

    python -m stochastic_cc.microbench
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .agent.loop import run_scenario
from .core.store import SQLiteStore
from .env.scenario import generate

RESULTS_DIR = os.path.join(os.getcwd(), "results")


@dataclass
class Point:
    n_agents: int
    policy: str
    oracle_per_commit_mean: float
    oracle_per_commit_std: float
    conflicts_per_commit_mean: float
    q_mean: float | None
    collisions: int


def run_point(width: int, height: int, n_agents: int, policy: str,
              seeds: list[int], max_steps: int, plan_latency_s: float = 0.0,
              planner_factory=None) -> Point:
    opc, cpc, qs = [], [], []
    for seed in seeds:
        sc = generate(seed=seed, width=width, height=height, n_agents=n_agents, mode="scatter")
        store = SQLiteStore(os.path.join(tempfile.mkdtemp(prefix="mb_"), "m.db"))
        planner = planner_factory(sc) if planner_factory else None
        res = run_scenario(store, sc, policy=policy, planner=planner,
                           plan_latency_s=plan_latency_s, max_steps=max_steps)
        s = res.summary
        committed = max(s["committed"], 1)
        opc.append(s["oracle_calls"] / committed)
        cpc.append((s["conflicts"] + s["rejected"]) / committed)
        if s["q"] is not None:
            qs.append(s["q"])
    return Point(
        n_agents=n_agents, policy=policy,
        oracle_per_commit_mean=float(np.mean(opc)),
        oracle_per_commit_std=float(np.std(opc)),
        conflicts_per_commit_mean=float(np.mean(cpc)),
        q_mean=float(np.mean(qs)) if qs else None,
        collisions=0,
    )


def density_sweep(width: int = 5, height: int = 5, agent_counts=(2, 4, 6, 8, 10, 12),
                  seeds=range(8), max_steps: int = 80,
                  plan_latency_s: float = 0.002, planner_factory=None) -> list[Point]:
    pts: list[Point] = []
    for n in agent_counts:
        if n >= width * height:
            continue
        for policy in ("replan", "repair"):
            pts.append(run_point(width, height, n, policy, list(seeds), max_steps,
                                 plan_latency_s, planner_factory=planner_factory))
    return pts


def plot(points: list[Point], width: int, height: int, path: str,
         planner_label: str = "mock planner") -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for policy, style in (("replan", dict(color="tab:red", ls="--", marker="o")),
                          ("repair", dict(color="tab:blue", ls="-", marker="o"))):
        sel = sorted([p for p in points if p.policy == policy], key=lambda p: p.n_agents)
        xs = [p.n_agents for p in sel]
        ys = [p.oracle_per_commit_mean for p in sel]
        es = [p.oracle_per_commit_std for p in sel]
        ax.errorbar(xs, ys, yerr=es, capsize=3, label=policy, **style)
    ax.set_xlabel(f"agents on a {width}x{height} grid  (contention / density)")
    ax.set_ylabel("oracle calls per committed move  (cost per progress)")
    ax.set_title("Controlled contention: repair vs. replan cost\n"
                 f"({planner_label}; lower is better)")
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
    ap.add_argument("--width", type=int, default=5)
    ap.add_argument("--height", type=int, default=5)
    ap.add_argument("--agents", default="2,4,6,8,10,12")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=80)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    width, height = args.width, args.height
    agent_counts = tuple(int(a) for a in args.agents.split(","))

    planner_factory = None
    if args.planner == "llm":
        from .agent.llm_planner import PromptCache
        from .measure import llm_factory
        cache = PromptCache(os.path.join(".cache", f"microbench_{args.model.replace(':', '_')}.json"))
        planner_factory = llm_factory(model=args.model, cache=cache)

    pts = density_sweep(width=width, height=height, agent_counts=agent_counts,
                        seeds=range(args.seeds), max_steps=args.max_steps,
                        planner_factory=planner_factory)
    path = os.path.join(RESULTS_DIR, f"microbench_{args.planner}_cost_gap.png")
    label = args.model if args.planner == "llm" else "mock planner"
    plot(pts, width, height, path, planner_label=label)

    print(f"controlled contention on {width}x{height} grid ({args.planner} planner)\n")
    print(f"{'n':>3} {'policy':>7} {'oracle/commit':>14} {'conflicts/commit':>17} "
          f"{'q':>5} {'collisions':>10}")
    for p in pts:
        q = f"{p.q_mean:.2f}" if p.q_mean is not None else "n/a"
        print(f"{p.n_agents:>3} {p.policy:>7} {p.oracle_per_commit_mean:>14.2f} "
              f"{p.conflicts_per_commit_mean:>17.2f} {q:>5} {p.collisions:>10}")

    # headline: ratio of replan to repair cost at the highest contention
    by_n: dict[int, dict[str, float]] = {}
    for p in pts:
        by_n.setdefault(p.n_agents, {})[p.policy] = p.oracle_per_commit_mean
    print("\nreplan / repair cost ratio (higher = bigger repair win):")
    for n in sorted(by_n):
        d = by_n[n]
        if "replan" in d and "repair" in d and d["repair"] > 0:
            print(f"  n={n}: {d['replan'] / d['repair']:.2f}x")
    print(f"\nfigure -> {path}")


if __name__ == "__main__":
    main()
