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

**Robustness result (uncapped, 5 seeds, 5 agent-counts, two models):**

| N/M=8 | 7b replan/repair | 14b replan/repair |
|---|---|---|
| 8 | **210×** | 1.18× |
| 12 | 38× | 0.46× |
| 16 | 27× | 1.33× |
| 20 | 26× | 1.92× |
| 24 | 39× | 2.23× |

**The gap collapses with a better model.** 7b replan costs 210–337 oracle
calls/claim (it thrashes — re-proposes contested resources); 14b replan costs
only 1–19 (it re-plans competently, respects occupancy). So the dramatic 7b gap
was **largely a weak-model artifact**, not a fundamental property. Uncapping made
7b look *worse* (confirming it wasn't a cap artifact) but the **two-model
comparison is decisive: the large gap is planner-quality-dependent.**

So the honest cost contribution, **after robustness**: the gap is **dominated by
planner quality**.
- Strong model (14b): replan is competent → repair buys only **~1–2×**.
- Weak model (7b): replan thrashes on contested resources → repair buys **25–210×**.

The defensible framing is therefore **not** "repair saves 100×". It is:
**semantic repair is an *equalizer for cheap/weak models* — it lets a weak model
coordinate about as cost-efficiently as a strong one** (7b+repair ≈ 1–9
calls/claim ≈ 14b+replan), without paying for the bigger model. The headline
"orders-of-magnitude" number is real only for weak planners and must not be
generalized.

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

**Update after the resource-scarce LLM run:** (b) showed a large gap (~45–210×)
with the 7b model.

**Update after robustness (two models):** the large gap **did not survive a
stronger model** — 14b shows only ~1–2×. The gap is **planner-quality-dependent**,
so the "orders of magnitude" headline is not generalizable. This pulls the result
back to a **solid workshop/preprint** with an honest, still-interesting story:
*safety is proven; repair is an equalizer that lets cheap/weak models coordinate
about as efficiently as expensive ones.* Top-tier on the cost angle is **not**
supported. The strongest, most defensible contributions are: (1) the verified
safety + atomic-commit characterization, (2) the regime map (when/why repair
helps), and (3) the cheap-model-equalizer result with its honest limits.

## 9. Converged results (Tier 1 + Tier 2)

Three-model study (M=8, N=16; `equalizer.png`, `model_quality_trend.png`):

| model | replan oracle/claim | repair oracle/claim | ratio |
|---|---|---|---|
| 3b  | ~6 | ~7 | ~0.9× (repair ≈ neutral) |
| 7b  | ~310 | ~8 | ~38× |
| 14b | ~19 | ~10 | ~1.9× |

- **The benefit is NON-MONOTONIC in planner quality** — it *peaks for mid-tier
  models*. A very weak model (3b) scatters (low contention → repair neutral or
  slightly worse); a mid model (7b) deterministically thrashes (repair huge);
  a strong model (14b) re-plans competently (repair mild). So "benefit shrinks
  with quality" is **false** as stated; the honest curve peaks in the middle.
- **The robust, defensible claim is the equalizer:** *repair keeps oracle cost
  low and stable (~7–10/claim) across all models, while replan is erratic and
  model-dependent (6–310).* Repair removes the catastrophic tail.
- **Branching (mock, `branching_gap.png`):** repair benefit grows with the number
  of shared resources M (1.0× at M=2 → ~2.4× at M=8–16), confirming the
  amortization mechanism scales with option count.
- **Safety generality (`test_document.py`):** off-grid serializable read-modify-
  write on shared "document" counters — no lost updates, version == commit count.
  Safety holds beyond the spatial domain.

**Final honest framing for the preprint.** Lead with: (1) *verified* safety
(formal + empirical, two domains); (2) the characterization — repair's benefit is
governed by contention and option count, via feasibility + amortization, and is
non-monotonic in planner quality; (3) the equalizer — repair makes coordination
cost stable and low across models, eliminating naive replan's catastrophic tail.
This is an honest, well-supported workshop/preprint; the cost angle is a
characterization, not an unconditional win.

## 10. Capability campaign — 9 models, 2 families (supersedes §9's 3-model trend)

Full sweep (M=8, N∈{8,16,24,32}, 6 seeds; `capability_curve.png`,
`capability_heatmap.png`, `capability_scale_mock.png`, `capability.json`).
The benefit is **bimodal — a capability threshold**, not a smooth curve:

| regime | models | replan/repair (N=16) | replan calls/claim |
|---|---|---|---|
| **thrashers** (below threshold) | llama3-1B; qwen 0.5/1.5/3/7B | 11–235× | 200–440 |
| **competent** (above threshold) | llama3-3/8B; qwen 14/32B | ~0.3–3× | 1–30 |

- **Threshold is family-specific and NOT clean in size.** llama crosses between
  1B→3B; qwen only by 14B; **qwen-7B is an anomaly that still thrashes** (44× at
  N=16). So capability, not parameter count, is the governing variable.
- **Equalizer holds robustly:** repair cost is stable (~1–17 calls/claim) across
  all 9 models and all contention; replan is the wild, model-dependent variable
  (1.2–440). Repair is essentially **catastrophe-insurance against weak/
  unpredictable planners**; for strong planners it is near-neutral (occasionally
  slightly negative at low contention, e.g. llama3-3/8B at N=16 → ~0.3–0.4×).
- **Scale (mock):** gap plateaus ~2.1–2.4× from N=16 to N=128 (bounded-gain).

**Cleanest honest headline:** *naive replan's coordination cost is erratic and
ranges over two orders of magnitude depending on the model (and is catastrophic
below a capability threshold); semantic repair makes the cost low and stable
regardless. Repair's value is therefore insurance against weak/unpredictable
planners, not a uniform speedup.* This is a genuinely nuanced, well-supported
result for the preprint — still a characterization, not a top-tier bombshell.

## 11. Mechanism diagnostic + the qwen-7B anomaly (`diagnose.py`)

We probed each model's top pick over many resource states
(`results/diagnose_thrash.png`):

| model | P(top = held) | thrash N=16 |
|---|---|---|
| qwen 0.5/1.5/3B, llama-1B | 0.33–0.48 | 11–235× |
| qwen 7B | **0.02** | **44×** |
| qwen 14/32B, llama-3/8B | 0.00 | ~0.3–3× |

- **Most thrashing is explained by occupancy-blindness:** weak models propose an
  *already-held* resource as their top choice; under replan that pick is
  re-proposed every conflict → thrash. Repair falls through to the free
  alternatives the planner also listed → rescued.
- **qwen-7B is an unexplained anomaly by static analysis:** it is occupancy-aware
  (P(held)=0.00 even with one free resource) and shares the same positional bias
  as the competent models, yet still thrashes 44×. Its thrashing is *dynamic*,
  not visible in single-state probes.
- **Likely cause + honest caveat:** near saturation, waiting agents spin-wait via
  replan (re-perceive → re-plan → fail, very fast on cache hits). The *count* of
  these spins depends on plan latency relative to hold time, which is sensitive
  to cache-hit rate and model speed. **So the exact replan magnitude is partly a
  timing artifact**, not purely reasoning quality. The robust claims survive
  (repair cost is stable/low; occupancy-blind models thrash; replan is erratic),
  but the precise ×numbers for occupancy-aware thrashers like 7B should be
  reported with this caveat.
