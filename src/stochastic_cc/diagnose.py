"""Mechanism diagnostic: why do some models thrash under replan?

Hypothesis: a model thrashes iff it proposes an *already-held* resource as its
top choice. Under replan that choice is re-proposed every conflict (thrash);
under repair the agent falls through to the free alternatives the planner also
listed. If the hypothesis holds, the thrash ratio (replan/repair) should track a
single quantity: P(top pick is held | a free resource exists).

We probe each model on many resource states (random held-subsets) and measure
that probability, then correlate with the measured thrash ratio from the
capability campaign (`results/capability.json`).

    python -m stochastic_cc.diagnose
"""

from __future__ import annotations

import json
import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .agent.llm_planner import PromptCache
from .capability import ROSTER, available_models
from .core.types import Cell
from .resource_bench import OllamaResourcePlanner

RESULTS_DIR = os.path.join(os.getcwd(), "results")


def _cells(m: int, held: set[int]) -> dict:
    return {(i, 0): Cell(i, 0, (f"h{i}" if i in held else None), None, "floor", 0)
            for i in range(m)}


def probe_model(tag: str, m: int = 8, samples_per_k: int = 6) -> tuple[float, float]:
    """Returns two failure modes of the top pick over random states (>=1 free):
      p_held   : fraction where the top pick is an already-held resource.
      p_lowest : fraction where the top pick is the lowest-index FREE resource
                 (a proxy for deterministic 'thundering-herd' fixation -- all
                 agents converging on the same free resource).
    """
    cache = PromptCache(os.path.join(".cache", f"resource_{tag.replace(':', '_')}.json"))
    planner = OllamaResourcePlanner(m, model=tag, seed=0, cache=cache)
    rng = random.Random(0)
    held_top = lowest_free_top = total = 0
    for k in range(1, m):  # 1..m-1 held => at least one free
        for _ in range(samples_per_k):
            held = set(rng.sample(range(m), k))
            free_sorted = sorted(set(range(m)) - held)
            cells = _cells(m, held)
            top = planner.plan(cells, "probe").candidates[0][0]
            total += 1
            if top in held:
                held_top += 1
            elif top == free_sorted[0]:
                lowest_free_top += 1
    cache.save()
    return held_top / max(total, 1), lowest_free_top / max(total, 1)


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    have = available_models()
    roster = [r for r in ROSTER if r[0] in have]

    # thrash ratios from the capability campaign (N=16)
    ratios: dict[str, float] = {}
    cap_path = os.path.join(RESULTS_DIR, "capability.json")
    if os.path.exists(cap_path):
        cap = json.load(open(cap_path))
        for tag, d in cap["models"].items():
            cell = d["n"].get("16")
            if cell:
                ratios[tag] = cell["ratio_mean"]

    print(f"{'model':<24} {'P(top held)':>12} {'P(lowest-free)':>15} {'thrash N=16':>13}", flush=True)
    rows = []
    for tag, family, size in roster:
        p_held, p_low = probe_model(tag)
        r = ratios.get(tag)
        rows.append((tag, family, size, p_held, p_low, r))
        print(f"{tag:<24} {p_held:>12.2f} {p_low:>15.2f} {('%.1fx' % r) if r else 'n/a':>13}", flush=True)

    # scatter: P(top held) vs thrash ratio -- the clean predictor for
    # occupancy-blind thrashers; qwen-7B is the labeled dynamic outlier.
    pts = [(ph, r, tag) for tag, _, _, ph, pl, r in rows if r is not None]
    if pts:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for x, r, tag in pts:
            outlier = x < 0.1 and r > 10  # occupancy-aware yet thrashing
            ax.scatter(x, r, s=45, color="tab:orange" if outlier else "tab:red")
            ax.annotate(tag.replace("-instruct", "").replace("qwen2.5:", "q").replace("llama3.", "l"),
                        (x, r), textcoords="offset points", xytext=(5, 3), fontsize=8)
        ax.set_yscale("log")
        ax.set_xlabel("P(top pick is a held resource | free exists)")
        ax.set_ylabel("thrash ratio  replan/repair  (N=16)")
        ax.set_title("Occupancy-blindness predicts thrashing\n(orange = occupancy-aware dynamic outlier, e.g. qwen-7B)")
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "diagnose_thrash.png"), dpi=130)
        plt.close(fig)
        print(f"\nfigure -> {RESULTS_DIR}/diagnose_thrash.png", flush=True)


if __name__ == "__main__":
    main()
