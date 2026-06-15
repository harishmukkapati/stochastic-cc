# Don't Lock the Oracle: Atomic Commits and Semantic Repair for LLM Multi-Agent Coordination

*Preprint — June 2026.*
*Author(s): [TODO]. Code & data: https://github.com/harishmukkapati/stochastic-cc*

## Abstract

Large language models (LLMs) are increasingly deployed as multi-agent systems
that act on shared, stateful environments. We argue that the resulting failures
— collisions, lost updates, deadlock — are fundamentally *concurrency-control*
problems, and that the correct treatment is classical and decoupled rather than
prompt-based. We present a three-tier architecture in which LLMs are **blind
operators** that perceive and act only through a single **Conditional Atomic
Commit (CAC)**: a serializable transaction that validates the versions an agent
observed, checks preconditions, and applies all mutations atomically, or rejects.
We prove (by exhaustive state-space checking and a TLA+ model) and empirically
confirm (zero collisions across 40+ real-LLM conditions and three domains) that
the CAC makes coordination safe by construction — without prompting, locks held
across inference, or compensating rollbacks.

We then study the *cost* of conflict handling, where the transaction body is an
expensive, stochastic oracle (an LLM call). We compare two policies: **replan**
(re-invoke the oracle on every conflict) and **semantic repair** (fall back to
the alternatives the oracle already produced, without a new call). Our central
finding is a careful characterization, not an unconditional win: repair's benefit
is governed by *contention intensity* and *option count*, is bounded because
contention and repair-feasibility are anti-correlated, and is **non-monotonic in
planner quality**. In open spatial domains the benefit is negligible (~1.05×); in
resource-scarce domains it ranges from neutral (a 3B model) to ~30–200× (a 7B
model that deterministically thrashes) to ~2× (a 14B model that re-plans
competently). The robust, model-independent effect is that **repair keeps
coordination cost low and stable while naive replan is erratic and
model-dependent (6–310 oracle calls per action)** — i.e. repair acts as a *cost
equalizer* that removes replan's catastrophic tail.

## 1. Introduction

Multi-agent LLM systems increasingly operate on shared mutable state: spatial
navigation, robotic actuation, shared documents, tool/quota pools. In these
settings agents routinely corrupt state — occupying the same coordinate,
overwriting each other's edits, or deadlocking — and a popular response is to
make the *prompt* smarter (negotiation, reflection, role-play). We take the
opposite view: these are textbook distributed-systems problems, and the right
fix is to **remove state management from the LLM entirely**.

Two failure modes recur. First, **epistemic drift**: an agent's belief about the
world diverges from reality because it reasons over its own unverified outputs.
Second, **time-of-check-to-time-of-use (TOCTOU)**: the long latency of an LLM
call opens a wide window in which the perceived state becomes stale before the
agent acts.

Our contributions are:

1. **A decoupled architecture** (Section 3) in which LLMs are blind operators
   over a single atomic-commit primitive, and conflict handling is infrastructure
   (a policy), never prompt engineering.
2. **A safety result** (Section 4): the CAC is collision-/lost-update-free,
   established by an exhaustive checker and a TLA+ model, and confirmed
   empirically across spatial, resource, and document domains.
3. **An honest cost characterization** (Section 5): we formalize the
   expensive-stochastic-oracle regime, derive a scaling law, and measure when
   semantic repair reduces oracle cost — finding the benefit bounded,
   regime-dependent, and non-monotonic in planner quality, but a robust *cost
   equalizer*.

We deliberately foreground the limits of the cost result (Section 7); the value
of this paper is a clear-eyed map of *when* the technique helps and why.

## 2. Background and related work

**Wave-1 multi-agent systems** (ChatDev, MetaGPT, Generative Agents) established
LLM collaboration but lack formal concurrency control on shared mutable state:
they offer no causal ordering across chat chains, a publish-subscribe pool
without version vectors, or per-agent isolated memory that precludes shared
manipulation altogether.

**Transactional agent frameworks** (2025–2026) add transaction-like semantics:
optimistic execution with compensating actions, Saga-style decomposition with
validation agents, versioned execution logs with localized repair, and
RL-tuned adaptive locking. We observe that, for state that can be committed
atomically, much of this machinery collapses to a single serializable commit:
optimistic compensation is unnecessary if nothing is applied until all resources
are secured; multi-step rollback is unnecessary if multi-resource actions commit
all-or-nothing.

**Classical concurrency control** (optimistic concurrency control, MVCC,
serializability) is the foundation we build on. Our novelty is not the mechanism
but the *regime*: the transaction body is a slow, costly, non-deterministic
oracle, which changes the economics of aborting and motivates the cost study in
Section 5.

## 3. System design

The architecture has three tiers.

**Tier 1 — authoritative state.** A versioned key-value store is the single
source of truth. Each cell carries `(occupant, object, terrain, version)`. The
only mutator is the **Conditional Atomic Commit**:

```
CAC(read_set, preconditions, mutations):    # one serializable transaction
  1. for (cell, v) in read_set: if store.version(cell) != v: return CONFLICT
  2. for p in preconditions:    if not p.holds(): return REJECTED
  3. for m in mutations:        apply(m); bump version
     return COMMITTED
```

Validating the read-set defeats TOCTOU (a commit fails if anything the agent
observed has changed); checking preconditions atomically at commit time
guarantees safety (e.g. a target cell is still empty). Multi-resource actions
(e.g. pushing an object) commit all cells in one transaction, so there is nothing
to compensate or roll back. No lock is ever held across an oracle call.

**Tier 2 — stateless coordination service.** A thin HTTP layer exposes perception
(`/state`) and actions (`/action/*`) over the CAC, mapping commit outcomes to
status codes (committed → 200, conflict → 409, rejected → 422). Because all
correctness lives in the Tier-1 transaction, the service is stateless and
horizontally scalable.

**Tier 3 — blind-operator agents.** Each agent runs Perceive → Plan → Act →
Reconcile. It perceives a window (with versions), plans via an oracle (an LLM or
a deterministic mock), and submits an action tagged with the versions it saw. It
never sees other agents' reasoning and never handles a database error.

**Conflict policies.** On a rejected commit, the *reconcile* step is a pluggable
policy:

- **replan**: discard and re-invoke the oracle next iteration (the naive
  baseline).
- **semantic repair**: fall back to the lower-ranked candidates the oracle
  *already produced*, in code, without a new oracle call; only re-invoke if those
  are exhausted.

## 4. Safety

**Formal.** We model the perceive/commit protocol in TLA+ (`spec/CAC.tla`) with
invariants `NoCollision` and `AllPresent`, and provide a dependency-free
exhaustive state-space checker (`verify.py`) that enumerates all interleavings
for a small configuration. The atomic-commit semantics explore 987 states with
**zero violations**; a naive *check-then-act* variant (acting on the
perceive-time snapshot without atomic re-validation) yields a **counterexample**
(an agent is overwritten) in 80 states. This isolates the guarantee: atomicity at
commit — not optimism, not prompting — is what makes coordination safe.

**Empirical.** Across every experimental condition — 40+ real-LLM runs over
spatial (grid), resource-pool, and document domains, 2–24 agents — we observe
**zero collisions / lost updates**, as expected from the serializable commit. An
off-grid serializable read-modify-write test (concurrent increments of shared
"document" counters) confirms no lost updates: each counter equals the number of
committed edits and the cell version.

Safety is necessary but, we stress, *not* the differentiator: any correct
serializable system achieves it. The interesting question is cost.

## 5. Cost characterization

**Regime and model.** Let contention intensity `rho` set the per-attempt commit
probability `p = e^{-rho}`. Expected oracle calls per completed action are
`1/p` for replan and `1 + (1-q)(1-p)/p` for repair, where `q` is repair
feasibility (the chance a fallback succeeds). The ratio tends to `1/(1-q)` as
contention grows — suggesting large savings. We show this is **not achieved in
practice**, because `p` and `q` are anti-correlated: when conflicts are frequent
(low `p`), free alternatives are scarce (low `q`).

**Spatial domain (low benefit).** On dense grids (up to 12 agents on 5×5), the
per-action conflict rate stays low (~3–7%) even at high occupancy, because agents
pick among several free neighbours. The gap is **~1.05×** — grids are a
low-contention-intensity regime where repair barely helps.

**Resource-scarce domain (the favorable regime).** With `M` shared resources,
`N>M` agents, and a hold time (dining-philosophers style), contention is high.
Here repair wins via two mechanisms: *feasibility* (a fallback succeeds) and
*amortization* (repair tries all `M` alternatives the oracle already ranked per
single call, while replan re-invokes per conflict). A mock planner shows the gap
scales with `M` (1.0× at M=2 → ~2.4× at M=8–16; `results/branching_gap.png`).

**Real LLMs and planner quality (the key nuance).** With real planners (M=8,
N=16) the gap is **non-monotonic in model quality**
(`results/model_quality_trend.png`):

| planner | replan calls/action | repair calls/action | ratio |
|---|---|---|---|
| qwen2.5-3B | ~6 | ~7 | ~0.9× |
| qwen2.5-7B | ~310 | ~8 | ~30–200× |
| qwen2.5-14B | ~19 | ~10 | ~2× |

A very weak model scatters (low contention, repair neutral); a mid-tier model
deterministically thrashes (re-proposing contested resources → replan explodes,
repair huge); a strong model re-plans competently (repair mild). The headline
"orders of magnitude" applies only to the thrashing mid-tier regime and does not
generalize.

**The robust effect — repair as a cost equalizer** (`results/equalizer.png`).
Across all models, **replan is erratic and model-dependent (6–310 calls/action)
while repair is low and stable (~7–10)**. Repair removes naive replan's
catastrophic tail, making coordination cost roughly independent of planner
quality. Equivalently, a cheap model with repair coordinates about as
cost-efficiently as an expensive model.

## 6. Discussion

Three takeaways. (i) **Safety is a solved, decoupled problem**: an atomic commit
suffices; prompt engineering is unnecessary and locks-across-inference are
harmful (they serialize the slow oracle and create queueing blow-up). (ii) **The
cost benefit of reusing the oracle's output is real but bounded**: governed by
contention and option count, capped by the `p`–`q` anti-correlation. (iii) The
practical value is **robustness, not peak savings**: repair eliminates the
pathological case where a naive agent re-asks a deterministic model that keeps
returning the same blocked answer.

## 7. Limitations and threats to validity

We state these prominently because they bound the claims.

- **The cost gap does not generalize.** It is regime-, option-count-, and
  planner-quality-dependent, and *non-monotonic*. The large numbers come from a
  specific (mid-tier, deterministic, resource-scarce, held) regime.
- **The mechanism is classical.** Atomic commit / OCC is not novel; our
  contribution is the regime framing, the safety decoupling, and the empirical
  characterization.
- **Scale and models are modest.** Experiments use small local models (3–14B) and
  small worlds (≤24 agents, ≤16 resources). We do not claim results at
  production scale, nor with frontier models.
- **Baselines.** We compare repair vs. replan on a common substrate; we do not
  reimplement prior frameworks (Atomix/SagaLLM/ALAS) as baselines. A "smarter
  replan" that reuses the ranked list is, in effect, repair.
- **Idealizations.** The analytic model assumes Poisson contention and a constant
  `q`; the empirical `q` declines with contention. Reported dollar/throughput
  projections (e.g. on DeepSeek pricing) are directional, not measured at scale.
- **Determinism.** Some of the mid-tier gap is amplified by temperature-0
  determinism; the two-model comparison, not a temperature sweep, is our control.

## 8. Conclusion

Treating LLM multi-agent coordination as concurrency control yields a clean,
verifiable safety guarantee via a single atomic commit, with no reliance on
prompting or held locks. The cost of conflict handling, where the transaction
body is an expensive stochastic oracle, is more subtle: semantic repair — reusing
the alternatives the oracle already produced — provides a bounded, regime- and
quality-dependent benefit, and most reliably acts as a *cost equalizer* that
stabilizes coordination cost across models. We hope the explicit characterization
of *when* this helps is more useful than an unconditional claim.

## Reproducibility

All code, the verification harness, and the experiment scripts are at
`https://github.com/harishmukkapati/stochastic-cc`. Experiments run on local
models via Ollama (`qwen2.5:{3b,7b,14b}-instruct`) at zero API cost; runs use
fixed seeds, `temperature=0`, and a prompt cache for determinism. `FINDINGS.md`
records the full result log including the intermediate negative results.
```
python -m stochastic_cc.verify         # exhaustive safety check
python -m stochastic_cc.microbench     # grid contention
python -m stochastic_cc.resource_bench --planner llm --model qwen2.5:7b-instruct ...
python -m stochastic_cc.model_quality  # equalizer + trend + branching
pytest                                  # 46 tests
```
