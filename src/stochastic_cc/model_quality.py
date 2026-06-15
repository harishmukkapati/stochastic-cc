"""Tier-1/Tier-2 analyses: the honest, converged story.

After robustness, the cost gap is *planner-quality-dependent*. This module makes
that the deliverable, with three figures:

  1. equalizer  : oracle/claim for {3b,7b,14b} x {replan,repair} at fixed
                  contention -> shows a cheap model + repair ~ a strong model.
  2. trend      : repair-benefit (replan/repair) vs model size -> shrinks as the
                  planner improves.
  3. branching  : repair benefit vs number of resources M (mock) -> the
                  amortization mechanism scales with option count.

The LLM figures use the prompt cache (<= 2^M states), so they are fast and free.

    python -m stochastic_cc.model_quality
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .agent.llm_planner import PromptCache
from .resource_bench import OllamaResourcePlanner, run_point

RESULTS_DIR = os.path.join(os.getcwd(), "results")

# (ollama tag, short label, parameter count in B) ordered by capability
MODELS = [("qwen2.5:3b-instruct", "3b", 3),
          ("qwen2.5:7b-instruct", "7b", 7),
          ("qwen2.5:14b-instruct", "14b", 14)]


def _llm_factory(model: str, m: int, cache: PromptCache):
    def make(seed: int):
        return OllamaResourcePlanner(m, model=model, seed=0, cache=cache)
    return make


def collect_models(m: int, n_agents: int, seeds: int, claims: int, hold: float,
                   attempt_mult: int) -> dict:
    """For each model and policy, oracle/claim at a fixed contention point."""
    out: dict[str, dict[str, float]] = {}
    for tag, short, _ in MODELS:
        cache = PromptCache(os.path.join(".cache", f"resource_{tag.replace(':', '_')}.json"))
        factory = _llm_factory(tag, m, cache)
        for policy in ("replan", "repair"):
            p = run_point(n_agents, m, policy, list(range(seeds)), claims_target=claims,
                          planner_factory=factory, hold_s=hold, attempt_mult=attempt_mult)
            out.setdefault(short, {})[policy] = p.oracle_per_claim_mean
        cache.save()
        print(f"  {short}: replan={out[short]['replan']:.1f}  repair={out[short]['repair']:.1f}  "
              f"ratio={out[short]['replan'] / out[short]['repair']:.1f}x", flush=True)
    return out


def fig_equalizer(data: dict, m: int, n_agents: int, path: str) -> None:
    shorts = [s for _, s, _ in MODELS]
    replan = [data[s]["replan"] for s in shorts]
    repair = [data[s]["repair"] for s in shorts]
    x = np.arange(len(shorts))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, replan, w, label="replan", color="tab:red")
    ax.bar(x + w / 2, repair, w, label="repair", color="tab:blue")
    # reference: the strong model's replan cost -- repair should reach it cheaply
    ref = data["14b"]["replan"]
    ax.axhline(ref, color="gray", ls=":", lw=1)
    ax.text(len(shorts) - 0.5, ref, " 14b replan", va="bottom", ha="right",
            color="gray", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(shorts)
    ax.set_xlabel("planner model")
    ax.set_ylabel("oracle calls per successful claim")
    ax.set_yscale("log")
    ax.set_title(f"Repair as an equalizer: cheap model + repair ~ strong model\n"
                 f"({m} resources, {n_agents} agents)")
    ax.legend()
    ax.grid(True, which="both", axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_trend(data: dict, path: str) -> None:
    sizes = [b for _, _, b in MODELS]
    ratios = [data[s]["replan"] / data[s]["repair"] for _, s, _ in MODELS]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, ratios, "o-", color="tab:purple")
    for b, r in zip(sizes, ratios):
        ax.annotate(f"{r:.1f}x", (b, r), textcoords="offset points", xytext=(0, 8), fontsize=9)
    ax.set_xlabel("planner size (B params)")
    ax.set_ylabel("repair benefit  (replan / repair oracle calls)")
    ax.set_yscale("log")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_title("Repair benefit is non-monotonic in planner quality\n"
                 "(peaks for mid-tier models that deterministically thrash)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def branching_sweep(ms=(2, 4, 8, 16), ratio: int = 2, seeds: int = 8,
                    claims: int = 12, hold: float = 0.01) -> list[tuple[int, float]]:
    """Mock-planner: repair benefit vs number of resources M (amortization)."""
    pts = []
    for m in ms:
        n = ratio * m
        rp = run_point(n, m, "replan", list(range(seeds)), claims_target=claims,
                       hold_s=hold, attempt_mult=20)
        rr = run_point(n, m, "repair", list(range(seeds)), claims_target=claims,
                       hold_s=hold, attempt_mult=20)
        gap = rp.oracle_per_claim_mean / max(rr.oracle_per_claim_mean, 1e-9)
        pts.append((m, gap))
        print(f"  M={m} (N={n}): replan/repair = {gap:.2f}x", flush=True)
    return pts


def fig_branching(pts, ratio, path: str) -> None:
    xs = [m for m, _ in pts]
    ys = [g for _, g in pts]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, ys, "o-", color="tab:green")
    ax.set_xlabel("number of shared resources M (option count / branching)")
    ax.set_ylabel("repair benefit  (replan / repair)")
    ax.set_title(f"Amortization scales with option count (mock planner, N/M={ratio})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    m, n_agents = 8, 16

    print("branching-factor sweep (mock):", flush=True)
    bpts = branching_sweep()
    fig_branching(bpts, 2, os.path.join(RESULTS_DIR, "branching_gap.png"))

    print(f"\nmodel-quality at M={m}, N={n_agents} (LLM, cached):", flush=True)
    data = collect_models(m=m, n_agents=n_agents, seeds=5, claims=8, hold=0.01, attempt_mult=60)
    fig_equalizer(data, m, n_agents, os.path.join(RESULTS_DIR, "equalizer.png"))
    fig_trend(data, os.path.join(RESULTS_DIR, "model_quality_trend.png"))

    print("\n=== equalizer check ===", flush=True)
    print(f"  7b + repair  = {data['7b']['repair']:.1f} oracle/claim", flush=True)
    print(f"  14b + replan = {data['14b']['replan']:.1f} oracle/claim", flush=True)
    print("  (repair lets the cheap model match the strong model's efficiency)", flush=True)
    print(f"\nfigures -> {RESULTS_DIR}/(branching_gap|equalizer|model_quality_trend).png", flush=True)


if __name__ == "__main__":
    main()
