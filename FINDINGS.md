# Findings — living research record

Companion to `PAPER.md` (the locked contribution statement). This logs what we
have actually established, with numbers and honest caveats. Update as results land.

---

## Status of the three pillars (Paper C)

| Pillar | State | Evidence |
|---|---|---|
| Safety (no collisions) | **Established** | Exhaustive checker + 40+ real-LLM conditions, all 0 collisions |
| "Don't lock the oracle" | **Established** | Cost model + first principles; vindicated by design |
| Cost payoff (repair < replan) | **Partial** | Clear in controlled microbench (mock); not yet large in organic real-LLM runs |

---

## 1. Thesis evolution (and the key methodological lesson)

- **Paper A** ("pessimism beats optimistic frameworks") — *dead*. It held only
  under a too-generous *linear* queueing model.
- **Paper B** ("adaptive cost-aware control wins") — *weak*. Adaptivity buys ~0%
  because one fixed policy is already near-optimal.
- **Paper C** ("don't lock the oracle; optimistic + semantic repair; `q` is the
  decisive variable") — *survived*.

**Lesson:** the optimism/pessimism winner *flipped* when we replaced linear with
realistic M/M/1 queueing (`results/fig4_model_sensitivity.png`). The simulation
alone cannot settle the quantitative question — `q`, latency, and contention must
be **measured**. This humility is baked into Paper C.

## 2. Safety — proven

- **Formal (exhaustive):** `stochastic_cc.verify` enumerates all interleavings for
  2 agents / 2×2 grid. Atomic commit: **987 states, zero violations**. Naive
  check-then-act: **counterexample found** (agent overwritten). TLA+ model in
  `spec/CAC.tla`.
- **Empirical:** **0 collisions** across every run — 24 (7b) + 16 (14b) real-LLM
  conditions, 2–10 agents, scatter/crossing/bottleneck.
- **Mechanism:** atomicity at commit (not optimism, not prompting) is the guarantee.

## 3. Repair feasibility `q` — measured

- High in open space, declines with contention (the thesis shape):
  - 14b bottleneck: `q` ≈ 1.00 (n=4) → ~0.70 (n=10).
  - Microbench (mock, 5×5): `q` 1.00 → 0.79 as agents 2 → 12.
- `q` is the lever for the whole cost story and is **geometry-dependent**
  (branching factor) — motivating the resource-graph generalization.

## 4. Cost gap (repair vs replan) — the open frontier

- **Controlled microbench (mock, forced contention):** repair's cost-per-progress
  stays ~flat while replan climbs; **gap widens to ~1.35×** at n=10
  (`results/microbench_mock_cost_gap.png`). First clean demonstration.
- **Organic real-LLM sweeps:** **no clear gap** — replan ≈ repair oracle counts
  (e.g. 14b bottleneck n=10: 472 vs 442). Root cause: conflict counts stay low
  (1–13/condition) because weak planners don't *sustain* contention.
- **Forced-contention real LLM (decisive run, 5×5, qwen-7b, n=4/8/12):** gap stays
  **small, ~1.04–1.07×**, because **per-move conflict rate is inherently low
  (~3–7%)** even at 48% occupancy. `results/microbench_llm_cost_gap.png`.

### Why the gap is small in grids (key diagnosis)

The scaling law `1/(1-q)` only bites at **high contention intensity rho** (where
`p = e^{-rho}` is small, i.e. most moves conflict). Grid navigation operates at
**low rho**: an agent picks among several free neighbours, so two agents rarely
target the *same* cell in the *same* think-window. Conflict rate ~5% ⇒
rho ≈ 0.05 ⇒ replan ≈ 1.05, repair ≈ 1.01 ⇒ ratio ~1.04. The measurements match.

**Implication:** the spatial grid (MAPF) is a *low-benefit regime* for the cost
story. A large gap requires a **resource-scarce domain** (many agents, few shared
resources — dining-philosophers style) that pushes rho high.

### Resource-scarce domain (`resource_bench.py`) — the favorable regime

Model: M shared resources, N agents (N > M), each repeatedly claim/hold/release
(claim = atomic commit). With **hold time** + **shared preference** (agents want
the same resource), contention becomes real (conflicts/claim 25–74) and the gap
opens:

| regime | replan/repair gap |
|---|---|
| grid (low rho) | ~1.05× |
| resources M=4, hold | ~1.8–1.95× |
| resources M=8, hold | **~2.4×** (N/M=2) |

Two refinements to the thesis (both important, both honest):

1. **The benefit has two mechanisms, not one.** (a) *Feasibility* `q` — a fallback
   succeeds (dominates in open/low-occupancy regimes). (b) *Amortization* — repair
   tries all M alternatives the oracle already ranked, per single oracle call,
   while replan re-calls the oracle on every conflict. In the scarce+hold regime
   **`q` collapses to ~0 yet repair still wins ~2.4×** purely by amortization. The
   gap scales with M (the option count / branching factor).
2. **The naive `1/(1-q)` law is not achieved**, because contention intensity and
   feasibility are **anti-correlated**: when conflicts are frequent (low p), free
   alternatives are scarce (low q). The real gap is bounded (~2–3×), not 10×.

### Real LLM in the scarce regime (`OllamaResourcePlanner`, qwen-7b, M=8, hold)

The gap is **far larger with a real LLM than with the mock**:

| N (agents) / M=8 | replan oracle/claim | repair oracle/claim | ratio |
|---|---|---|---|
| 8 (N/M=1) | 58 | 1.0 | ~58× |
| 16 (N/M=2) | 201 | 2.0 | ~100× |
| 24 (N/M=3) | 288 | 6.4 | ~45× |

Repair stays ~flat (1–6 calls/claim); replan explodes to **tens–hundreds of
oracle calls per claim**. (`results/resource_bench_llm_qwen2.5_7b-instruct_cost_gap.png`)

**Why so much bigger than the mock (~2.4×):** the LLM at `temperature=0` is
deterministic and positionally biased, so all agents re-propose the *same*
contested resource. Naive **replan re-asks the model every conflict and gets the
same blocked answer → it thrashes.** Repair asks once and falls back through the
ranked list in code → stays cheap. So the gap measures **the cost of discarding
the oracle's ranked alternatives under contention.**

**Honest caveats (must be stated in the paper):**
- Favorable regime (scarce, held resources, N≥M).
- Magnitude is amplified by (a) deterministic thrashing and (b) a `max_attempts`
  cap (replan agents may not finish all claims). The *direction* (replan cost
  grows unbounded, repair stays flat) is robust; the exact ×number is regime /
  model / cap dependent.
- A "smarter replan" that reuses the ranked list *is* repair — so this is partly
  a statement about the naive baseline.

**Robustness checks still owed:** raise `max_attempts` so replan completes all
claims (removes cap distortion); add a `temperature>0` replan baseline (show it's
not *purely* determinism). With those, this is a strong, defensible headline.

So the honest cost contribution: **repair amortizes the expensive oracle over the
alternatives it already produced. Negligible on open grids; ~2–3× in scarce
domains with a deterministic-but-unbiased planner; one-to-two orders of magnitude
with a real (deterministic, biased) LLM under contention, because naive replan
thrashes.**

## 5. Scaling law and cost projections

- Oracle calls/move: replan = `1/p`, repair = `1 + (1-q)(1-p)/p`, `p = e^{-rho}`.
- **Cost-reduction factor → `1/(1-q)`** as contention rises (q=0.9 → 10×, 0.95 →
  20×). Interactive canvas: `cost-at-scale.canvas.tsx`.
- **Experiment cost (DeepSeek `deepseek-chat`):** a standard paper sweep is
  ~$5–20; an ambitious campaign with 1,000-agent runs is low hundreds. Money is
  not a constraint; **throughput / rate limits** are (replan needs ~4.5× the
  inference calls at busy contention).

## 6. What's built (all tested, pushed)

```
core/    types · store (CAC, serializable) · metrics (q pipeline) · engine
service/ FastAPI /state + /action over the CAC (stateless)
env/     seeded contention testbed (scatter/crossing/bottleneck)
agent/   blind-operator loop · MockPlanner · OllamaPlanner · repair/replan
top      analytic + sim + experiments (kill-switch) · measure (sweeps) ·
         microbench (forced contention) · verify (exhaustive checker)
spec/    CAC.tla (+ how to run TLC)
```
43 tests green.

## 7. Open questions / next

1. **Does the cost gap appear & grow with a real LLM under forced contention?**
   (running) — the make-or-break for a top-tier claim.
2. **Magnitude at scale** — need a regime where the gap is large, not ~1.3×.
3. **Generality** — abstract the substrate to an arbitrary resource graph; sweep
   branching factor (turns "MAPF paper" into "coordination over shared resources").
4. **Baselines (P5)** — faithful Atomix/SagaLLM/ALAS comparators.
5. **Differentiation** from Saga / long-lived-transaction literature.

## 8. Honest current verdict

Workshop / solid-venue worthy **now** (verified artifact + characterization +
honest negative results).

**Update after the decisive run:** the cost payoff is **regime-dependent and small
in spatial domains** (~1.05× even under forced grid contention), because grid
conflict rates are inherently low. Two honest paths:
- **(a) Lead with safety + regime characterization** — "repair helps only at high
  contention intensity; grids don't reach it" is a clean, defensible result that
  does not overclaim. Strong workshop / solid-venue paper.
- **(b) Chase the high-rho regime** — build a resource-scarce (dining-philosophers)
  domain where most actions contend, to demonstrate the large gap the scaling law
  predicts. Higher ceiling, but must avoid looking cherry-picked.

Top-tier now hinges on (b) landing a large, *credible* gap; if it doesn't, (a) is
the honest paper.

**Update after the resource-scarce LLM run:** (b) **landed a large gap** — ~45–100×
in oracle calls/claim with a real LLM under resource contention. This materially
lifts the paper *if it survives the robustness checks* (raise max_attempts;
temperature>0 replan). The credible, defensible claim is: "naive replan's oracle
cost grows without bound under contention while repair stays flat; in resource-
scarce settings with a real LLM the gap is 1–2 orders of magnitude." That is a
genuinely strong result — pending hardening so reviewers can't dismiss it as a
capped/deterministic artifact.
