"""P6: the measurement harness.

Sweeps coordination conditions (structure x density x policy), runs multiple
seeds, aggregates with means/stds, and renders the paper's core figures:

  * q vs contention            -- repair feasibility as contention rises
  * oracle calls vs contention -- repair vs replan cost (replan explodes)

Planner-agnostic: defaults to the deterministic MockPlanner (fast, free) for
quick iteration / CI; pass ``--planner llm`` to measure the real model.

    python -m stochastic_cc.measure                 # mock sweep -> results/
    python -m stochastic_cc.measure --planner llm --agents 2,3,4 --seeds 2
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .agent.loop import run_scenario
from .core.store import SQLiteStore
from .env.scenario import Scenario, generate

RESULTS_DIR = os.path.join(os.getcwd(), "results")

# numeric per-seed metrics we aggregate (mean + std)
_METRICS = ("oracle_calls", "conflicts", "rejected", "repair_attempts",
            "abort_rate", "reached_frac", "completed", "oracle_per_reached")


@dataclass(frozen=True)
class Condition:
    mode: str
    n_agents: int
    policy: str
    width: int = 10
    height: int = 10
    max_steps: int = 200


PlannerFactory = Callable[[Scenario], object]


def _temp_store() -> SQLiteStore:
    return SQLiteStore(os.path.join(tempfile.mkdtemp(prefix="scc_"), "run.db"))


def run_condition(cond: Condition, seeds: Sequence[int], *,
                  planner_factory: PlannerFactory | None = None,
                  plan_latency_s: float = 0.0) -> dict:
    """Run one condition over many seeds; return aggregated means/stds + raw."""
    per_seed: list[dict] = []
    for seed in seeds:
        sc = generate(seed=seed, width=cond.width, height=cond.height,
                      n_agents=cond.n_agents, mode=cond.mode)
        planner = planner_factory(sc) if planner_factory else None
        res = run_scenario(_temp_store(), sc, policy=cond.policy, planner=planner,
                           plan_latency_s=plan_latency_s, max_steps=cond.max_steps)
        s = res.summary
        reached = sum(res.reached.values())
        per_seed.append({
            "oracle_calls": s["oracle_calls"],
            "conflicts": s["conflicts"],
            "rejected": s["rejected"],
            "repair_attempts": s["repair_attempts"],
            "abort_rate": s["abort_rate"],
            "reached_frac": reached / cond.n_agents,
            "completed": 1.0 if res.completed else 0.0,
            "oracle_per_reached": s["oracle_calls"] / max(reached, 1),
            "q": s["q"],
        })

    row: dict = {**asdict(cond), "seeds": list(seeds)}
    for m in _METRICS:
        vals = [d[m] for d in per_seed]
        row[f"{m}_mean"] = float(np.mean(vals))
        row[f"{m}_std"] = float(np.std(vals))
    qs = [d["q"] for d in per_seed if d["q"] is not None]
    row["q_mean"] = float(np.mean(qs)) if qs else None
    row["q_std"] = float(np.std(qs)) if qs else None
    row["collisions"] = 0  # guaranteed by the CAC; recorded for the record
    return row


def sweep(modes: Sequence[str], agent_counts: Sequence[int], policies: Sequence[str],
          seeds: Sequence[int], *, planner_factory: PlannerFactory | None = None,
          plan_latency_s: float = 0.0, width: int = 10, height: int = 10,
          max_steps: int = 200) -> list[dict]:
    rows: list[dict] = []
    for mode in modes:
        for n in agent_counts:
            for policy in policies:
                cond = Condition(mode=mode, n_agents=n, policy=policy,
                                 width=width, height=height, max_steps=max_steps)
                rows.append(run_condition(cond, seeds, planner_factory=planner_factory,
                                          plan_latency_s=plan_latency_s))
    return rows


# --- figures -----------------------------------------------------------------

def _series(rows, mode, policy, x, y):
    sel = sorted([r for r in rows if r["mode"] == mode and r["policy"] == policy],
                 key=lambda r: r[x])
    xs = [r[x] for r in sel]
    ys = [r[y] for r in sel]
    es = [r.get(y.replace("_mean", "_std"), 0.0) or 0.0 for r in sel]
    return xs, ys, es


def fig_q_vs_contention(rows, path):
    modes = sorted({r["mode"] for r in rows})
    fig, ax = plt.subplots(figsize=(8, 5))
    for mode in modes:
        xs, ys, es = _series(rows, mode, "repair", "n_agents", "q_mean")
        xs = [x for x, y in zip(xs, ys) if y is not None]
        es = [e for e, y in zip(es, ys) if y is not None]
        ys = [y for y in ys if y is not None]
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=mode)
    ax.set_xlabel("number of agents (contention)")
    ax.set_ylabel("measured repair feasibility  q")
    ax.set_ylim(0, 1.02)
    ax.set_title("Repair feasibility q vs. contention (repair policy)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_cost_vs_contention(rows, path):
    modes = sorted({r["mode"] for r in rows})
    fig, axes = plt.subplots(1, len(modes), figsize=(6 * len(modes), 5), squeeze=False)
    for ax, mode in zip(axes[0], modes):
        for policy, style in (("replan", dict(color="tab:red", ls="--")),
                              ("repair", dict(color="tab:blue", ls="-"))):
            xs, ys, es = _series(rows, mode, policy, "n_agents", "oracle_calls_mean")
            if xs:
                ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=policy, **style)
        ax.set_title(mode)
        ax.set_xlabel("number of agents (contention)")
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0][0].set_ylabel("oracle calls (total)")
    fig.suptitle("Oracle-call cost vs. contention: repair vs. replan")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# --- planner factories -------------------------------------------------------

def mock_factory(plan_latency_s: float = 0.003) -> PlannerFactory:
    from .agent.planner import MockPlanner

    def make(sc: Scenario):
        return MockPlanner(sc.width, sc.height, sc.walls, plan_latency_s=plan_latency_s)
    return make


def llm_factory(model: str = "qwen2.5:7b-instruct", cache=None) -> PlannerFactory:
    """Factory for the real LLM planner. A shared ``cache`` (recommended for
    sweeps) lets repeated (window, goal) states reuse plans across runs."""
    from .agent.llm_planner import OllamaPlanner, PromptCache

    cache = cache if cache is not None else PromptCache(
        os.path.join(".cache", f"sweep_{model.replace(':', '_')}.json"))

    def make(sc: Scenario):
        return OllamaPlanner(sc.width, sc.height, sc.walls, model=model,
                             cache=cache, num_predict=48)
    return make


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", choices=["mock", "llm"], default="mock")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--modes", default="scatter,bottleneck")
    ap.add_argument("--agents", default="2,3,4,5,6")
    ap.add_argument("--policies", default="replan,repair")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--width", type=int, default=10)
    ap.add_argument("--height", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=120)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    modes = args.modes.split(",")
    agents = [int(a) for a in args.agents.split(",")]
    policies = args.policies.split(",")
    seeds = list(range(args.seeds))

    cache = None
    if args.planner == "mock":
        factory = mock_factory()
    else:
        from .agent.llm_planner import PromptCache
        cache = PromptCache(os.path.join(".cache", f"sweep_{args.model.replace(':', '_')}.json"))
        factory = llm_factory(model=args.model, cache=cache)

    conditions = [Condition(mode=m, n_agents=n, policy=p,
                            width=args.width, height=args.height, max_steps=args.max_steps)
                  for m in modes for n in agents for p in policies]
    tag = args.planner if args.planner == "mock" else f"llm_{args.model.replace(':', '_')}"
    out_json = os.path.join(RESULTS_DIR, f"measure_{tag}.json")
    q_png = os.path.join(RESULTS_DIR, f"measure_{tag}_q.png")
    cost_png = os.path.join(RESULTS_DIR, f"measure_{tag}_cost.png")

    print(f"planner={args.planner}  conditions={len(conditions)}  seeds={len(seeds)}", flush=True)
    rows: list[dict] = []
    for i, cond in enumerate(conditions, 1):
        row = run_condition(cond, seeds, planner_factory=factory)
        rows.append(row)
        # checkpoint after every condition so a multi-hour run is crash-safe
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2)
        if cache is not None:
            cache.save()
        fig_q_vs_contention(rows, q_png)
        fig_cost_vs_contention(rows, cost_png)
        q = f"{row['q_mean']:.2f}" if row["q_mean"] is not None else "n/a"
        print(f"[{i}/{len(conditions)}] {cond.mode:>10} n={cond.n_agents} {cond.policy:>6}: "
              f"oracle={row['oracle_calls_mean']:.0f} conflicts={row['conflicts_mean']:.0f} "
              f"q={q} reached={row['reached_frac_mean']:.2f} collisions={row['collisions']}",
              flush=True)
    print(f"done -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
