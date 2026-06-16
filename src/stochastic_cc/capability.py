"""Capability campaign: how repair's benefit depends on planner quality.

Produces three figures (all free, local Ollama, cached):
  1. capability curve  : repair benefit (replan/repair) vs model size, two
                         families, with error bars over seeds.
  2. contention heatmap: repair benefit over (model) x (agent count).
  3. scale (mock)      : repair benefit vs agent count at large N.

Robust to partial model availability (queries /api/tags) and checkpoints
results JSON + figures after every model.

    python -m stochastic_cc.capability
"""

from __future__ import annotations

import json
import os
import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .agent.llm_planner import PromptCache
from .resource_bench import OllamaResourcePlanner, run_point

RESULTS_DIR = os.path.join(os.getcwd(), "results")

# full intended roster: (tag, family, size_B); unavailable models are skipped
ROSTER = [
    ("qwen2.5:0.5b-instruct", "qwen2.5", 0.5),
    ("qwen2.5:1.5b-instruct", "qwen2.5", 1.5),
    ("qwen2.5:3b-instruct", "qwen2.5", 3.0),
    ("qwen2.5:7b-instruct", "qwen2.5", 7.0),
    ("qwen2.5:14b-instruct", "qwen2.5", 14.0),
    ("qwen2.5:32b-instruct", "qwen2.5", 32.0),
    ("llama3.2:1b", "llama3", 1.0),
    ("llama3.2:3b", "llama3", 3.0),
    ("llama3.1:8b", "llama3", 8.0),
]
FAMILY_COLOR = {"qwen2.5": "tab:blue", "llama3": "tab:orange"}


def available_models() -> set[str]:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=10) as r:
            tags = json.loads(r.read()).get("models", [])
        return {m.get("name", "").split("@")[0] for m in tags} | {m.get("model", "") for m in tags}
    except Exception:
        return set()


def _ratio_stats(rp, rr) -> tuple[float, float]:
    """Matched-seed ratio replan/repair: mean and std over seeds."""
    pairs = list(zip(rp.oracle_per_claim_samples, rr.oracle_per_claim_samples))
    ratios = [a / max(b, 1e-9) for a, b in pairs]
    return float(np.mean(ratios)), float(np.std(ratios))


def run_campaign(ns=(8, 16, 24, 32), m: int = 8, seeds: int = 6, claims: int = 8,
                 hold: float = 0.01, attempt_mult: int = 60) -> dict:
    have = available_models()
    roster = [r for r in ROSTER if r[0] in have]
    print(f"available models in roster: {[r[0] for r in roster]}", flush=True)

    results: dict = {"m": m, "ns": list(ns), "seeds": seeds, "models": {}}
    for tag, family, size in roster:
        cache = PromptCache(os.path.join(".cache", f"resource_{tag.replace(':', '_')}.json"))

        def factory(seed: int, _tag=tag):
            return OllamaResourcePlanner(m, model=_tag, seed=0, cache=cache)

        per_n: dict[str, dict] = {}
        for n in ns:
            rp = run_point(n, m, "replan", list(range(seeds)), claims_target=claims,
                           planner_factory=factory, hold_s=hold, attempt_mult=attempt_mult)
            rr = run_point(n, m, "repair", list(range(seeds)), claims_target=claims,
                           planner_factory=factory, hold_s=hold, attempt_mult=attempt_mult)
            rmean, rstd = _ratio_stats(rp, rr)
            per_n[str(n)] = {
                "replan_mean": rp.oracle_per_claim_mean, "replan_std": rp.oracle_per_claim_std,
                "repair_mean": rr.oracle_per_claim_mean, "repair_std": rr.oracle_per_claim_std,
                "ratio_mean": rmean, "ratio_std": rstd,
            }
            cache.save()
            print(f"  {tag} N={n}: replan={rp.oracle_per_claim_mean:.1f} "
                  f"repair={rr.oracle_per_claim_mean:.1f} ratio={rmean:.2f}x", flush=True)
        results["models"][tag] = {"family": family, "size": size, "n": per_n}
        _save(results)
        _figs(results)
    return results


def _save(results: dict) -> None:
    with open(os.path.join(RESULTS_DIR, "capability.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)


def _figs(results: dict) -> None:
    fig_curve(results, os.path.join(RESULTS_DIR, "capability_curve.png"))
    fig_heatmap(results, os.path.join(RESULTS_DIR, "capability_heatmap.png"))


def fig_curve(results: dict, path: str, n_ref: int = 16) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    by_family: dict[str, list] = {}
    for tag, d in results["models"].items():
        cell = d["n"].get(str(n_ref))
        if cell is None:
            continue
        by_family.setdefault(d["family"], []).append((d["size"], cell["ratio_mean"], cell["ratio_std"]))
    for fam, pts in by_family.items():
        pts.sort()
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; es = [p[2] for p in pts]
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=fam,
                    color=FAMILY_COLOR.get(fam))
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("planner size (B params, log)")
    ax.set_ylabel(f"repair benefit  replan/repair  (N={n_ref})")
    ax.set_title("Repair benefit vs. planner capability (two families, +/- std over seeds)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_heatmap(results: dict, path: str) -> None:
    models = sorted(results["models"].items(), key=lambda kv: (kv[1]["family"], kv[1]["size"]))
    ns = results["ns"]
    mat = np.array([[results["models"][tag]["n"].get(str(n), {}).get("ratio_mean", np.nan)
                     for n in ns] for tag, _ in models])
    if mat.size == 0:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(models) + 1.5))
    norm = matplotlib.colors.LogNorm(vmin=max(np.nanmin(mat), 0.5), vmax=max(np.nanmax(mat), 1.0))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", norm=norm)
    ax.set_xticks(range(len(ns))); ax.set_xticklabels([f"N={n}" for n in ns])
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([f"{d['family'].split('.')[0]} {d['size']:g}B" for _, d in models])
    for i in range(len(models)):
        for j in range(len(ns)):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                        color="white" if v > 5 else "black", fontsize=8)
    ax.set_title("Repair benefit (replan/repair) by model x contention")
    fig.colorbar(im, ax=ax, label="replan/repair")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def scale_mock(ns=(8, 16, 32, 64, 128), m: int = 8, seeds: int = 6,
               claims: int = 10, hold: float = 0.01) -> None:
    """Mock planner: repair benefit at large agent counts (cost-model regime)."""
    xs, ys = [], []
    for n in ns:
        rp = run_point(n, m, "replan", list(range(seeds)), claims_target=claims,
                       hold_s=hold, attempt_mult=30)
        rr = run_point(n, m, "repair", list(range(seeds)), claims_target=claims,
                       hold_s=hold, attempt_mult=30)
        xs.append(n); ys.append(rp.oracle_per_claim_mean / max(rr.oracle_per_claim_mean, 1e-9))
        print(f"  scale N={n}: ratio={ys[-1]:.2f}x", flush=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, ys, "o-", color="tab:green")
    ax.set_xlabel(f"agents (M={m} resources, mock planner)")
    ax.set_ylabel("repair benefit  replan/repair")
    ax.set_title("Scale: repair benefit vs. agent count (mock planner)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "capability_scale_mock.png"), dpi=130)
    plt.close(fig)


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("scale sweep (mock):", flush=True)
    scale_mock()
    print("\ncapability campaign (LLM, cached):", flush=True)
    run_campaign()
    print(f"\nfigures -> {RESULTS_DIR}/capability_*.png", flush=True)


if __name__ == "__main__":
    main()
