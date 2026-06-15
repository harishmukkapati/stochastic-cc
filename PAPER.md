# Paper C — Contribution Statement (locked)

**Status:** committed direction as of the cost-model kill-switch results.
Supersedes the earlier "Paper A (pessimism wins)" and "Paper B (adaptive wins)"
framings, both of which the realistic-queueing analysis weakened (see
`src/stochastic_cc/` and `results/fig4_model_sensitivity.png`).

---

## Working title

**"Don't Lock the Oracle: Optimistic Concurrency and Semantic Repair for
Expensive Stochastic Transactions in LLM Multi-Agent Systems"**

## One-sentence thesis

When the body of a transaction is a slow, costly, non-deterministic oracle (an
LLM call), holding shared state under a lock across that call is self-defeating;
the right design is optimistic concurrency with a brief atomic commit plus
**cheap code-level semantic repair**, and the variable that actually governs
system cost is **repair feasibility `q`** — not the classical optimism-vs-
pessimism choice.

## The regime (why this is a real problem)

Classical concurrency control assumes aborts are cheap (re-run a microsecond CPU
transaction). LLM agents invert this: each "plan" costs seconds of latency `L`
and dollars of tokens `T`. We formalize this as the **expensive-stochastic-
transaction** regime and show its design implications differ from both classical
CC and the 2025-26 "transactional agent" frameworks.

## What the kill-switch established (motivation, already done)

1. **Re-invoking the oracle on every abort (optimistic-replan) explodes** with
   contention — never the answer.
2. **Holding a reservation across the oracle call (pessimistic) is a trap** under
   realistic (M/M/1) queueing — peers queue behind the slow call.
3. **Robust, model-independent insight:** optimistic concurrency + cheap semantic
   repair avoids *both* the token blow-up and the queueing blow-up.
4. **Honest limit:** the optimism/pessimism winner flips with the queueing
   assumption, so simulation cannot settle the quantitative question — the real
   driver `q` (and real `L`, contention) must be **measured**, not assumed.

## Central research question

> When an optimistic action conflicts, **when can it be repaired in code without
> re-invoking the oracle (cost ~0), and when must the oracle be re-invoked (cost
> `c = αL + βT`)?** Characterize this **repair-feasibility frontier `q`** and
> exploit it.

## Contributions

- **C1 — Regime + finding.** Formalize the expensive-stochastic-transaction
  regime; show analytically and empirically that locking the oracle is dominated,
  and that optimistic + semantic repair is near-optimal across contention.
- **C2 — Mechanism.** A consolidated, verified primitive: versioned optimistic
  concurrency with a single atomic commit (CAC), no locks held across inference;
  multi-resource actions commit all-or-nothing in one atomic step (no Saga, no
  compensation). Show the four prior frameworks' machinery collapses to this for
  atomically-committable state.
- **C3 — Semantic repair.** Define code-level repair for conflicts (retarget /
  local patch) and characterize `q` empirically as a function of task structure
  and contention; show repair, not policy choice, is the dominant cost lever.
- **C4 — Verification.** Machine-checked safety (TLA+: `NoCollision`,
  `NoLostMove`, `NoStaleApply`) + Jepsen-style linearizability of the running
  system. (Safety is table stakes, deliberately not the headline.)
- **C5 — Measured evaluation.** Real LLM agents on a contended MAPF-style
  testbed: report tokens/$ and latency under swept contention, with **measured
  `q` and `L`** (replacing the simulation's assumed parameters), against real
  baselines.

The intellectual center is **C1 + C3** (the "don't lock the oracle" finding and
the repair-feasibility frontier). C2/C4 are credibility; C5 is proof.

## Evaluation plan

- **Testbed:** N agents contending for shared cells (MAPF + object-push), plus a
  second non-spatial domain (e.g. contended document/section edits) to show the
  claim is about shared-state coordination, not grids.
- **Independent variables (sweep):** number of agents (contention), oracle cost
  profile (cheap/fast vs expensive/slow model), and **task structure that varies
  `q`** (open space vs bottlenecks where repair is hard).
- **Primary metrics:** tokens/$ per completed task; goodput; measured `q`.
  **Secondary:** abort rate, p50/p99 latency. **Sanity (must be ~perfect for any
  correct system, explicitly *not* the contribution):** collision = 0, deadlock = 0.
- **Baselines:** optimistic-replan (no repair); pessimistic lock-the-oracle;
  Atomix-style optimistic+compensation; SagaLLM-style rollback; ALAS-style log
  repair; **ours** = CAC + semantic repair.
- **Hypotheses:**
  - H1: all correct systems hit 0 collisions/deadlocks (safety is not the diff).
  - H2: CAC + repair achieves lowest tokens/$ across contention; gap over
    lock-the-oracle widens with oracle cost.
  - H3: cost scales with measured `q`; where `q` is high, repair dominates; where
    `q` is low, all policies converge (and cost is unavoidable).

## Positioning vs prior frameworks

- **Atomix (optimistic + compensation):** can't compensate already-applied shared
  state; assumes cheap retries. We commit all-or-nothing atomically → nothing to
  compensate.
- **SagaLLM (rollback):** pays the expensive oracle repeatedly on long
  transactions. We avoid multi-step rollback by atomic multi-resource commit.
- **ALAS (async log repair):** offline/log-based; we do synchronous, in-commit
  validation + online semantic repair.
- **ATCC (RL-tuned locking):** optimizes locking we show should not exist on the
  critical path; we need no learned policy.

## Honest limitations / risks

- The dominance of repair hinges on `q` being non-trivial in practice — **the
  whole paper rests on measuring `q` > some threshold on real tasks.** If real
  `q` is near 0, optimistic and pessimistic converge and the contribution shrinks
  to "safety + a negative result."
- Reproducibility under LLM non-determinism: fixed seeds/temperature, response
  caching, variance reporting, released harness.
- Cost is provider-dependent: report tokens (neutral) as primary, $ as derived.

## Venue

Best fit: **MLSys / EuroSys** (systems-for-ML, cost/throughput + verification).
Reach: **SOSP/OSDI** if scale (100s of agents) and a second domain are strong.
Floor for the resume/timeline: top-tier-colocated **workshop + arXiv** secured
early, full version to the main venue.

## Immediate next step

Build the minimal Option-A core (CAC + blind agents) **instrumented to measure
`q` and `L`** with a few real LLM agents — replacing the simulation's assumed
parameters with measured ones. The simulation has reached its useful limit.
