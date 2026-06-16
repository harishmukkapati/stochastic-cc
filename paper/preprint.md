# Don't Lock the Oracle: Atomic Commits and Semantic Repair for LLM Multi-Agent Coordination

**Harish Mukkapati**
*Georgia Institute of Technology* · `hmukkapati3@gatech.edu`
Code and data: `https://github.com/harishmukkapati/stochastic-cc`

*Preprint, June 2026.*

---

## Abstract

Large language models (LLMs) are increasingly deployed as multi-agent systems that
act on shared, stateful environments. We contend that the resulting failures —
collisions, lost updates, and deadlock — are concurrency-control problems, and that
they are best addressed by classical, decoupled mechanisms rather than by prompt
engineering. We present a three-tier architecture in which agents are *blind
operators* that perceive and act only through a single Conditional Atomic Commit
(CAC): a serializable transaction that validates the versions an agent observed,
checks preconditions, and applies all mutations atomically or rejects. Using an
exhaustive state-space checker and a TLA+ model, and confirmed empirically by zero
collisions across more than forty real-LLM conditions and three domains, we show
that the CAC makes coordination safe by construction, without prompting, without
locks held across inference, and without compensating rollbacks.

We then study the *cost* of conflict handling in the regime where the transaction
body is an expensive, stochastic oracle (an LLM call). We compare two policies:
*replan*, which re-invokes the oracle on every conflict, and *semantic repair*,
which falls back to the alternatives the oracle already produced without a new call.
The benefit of repair is conditional. It is governed by contention intensity and by
the number of available alternatives; it is bounded, because contention and
repair-feasibility are anti-correlated; and it is bimodal in planner capability.
Across nine models from two families (Qwen2.5, 0.5–32B; Llama-3, 1–8B) we observe a
capability threshold: below it, naive replan thrashes (200–440 oracle calls per
action) and repair yields one-to-two orders of magnitude fewer calls; above it,
replan is competent and repair is approximately neutral (1–3×). The threshold is
family-specific and is not a clean function of model size. The robust,
model-independent effect is that repair keeps coordination cost low and stable
(approximately 1–17 calls per action) while naive replan is erratic and
model-dependent (1.2–440). Repair thus behaves as insurance against weak or
unpredictable planners rather than as a uniform speedup.

**Keywords:** LLM multi-agent systems, concurrency control, optimistic concurrency,
coordination, agent infrastructure.

## 1. Introduction

Multi-agent LLM systems increasingly operate on shared mutable state, including
spatial navigation, robotic actuation, shared documents, and pools of tools or API
quotas. In these settings agents frequently corrupt shared state by occupying the
same coordinate, overwriting one another's edits, or deadlocking. A common response
is to make the prompt more capable through negotiation, reflection, or role-play. We
take the opposite position: these are classical distributed-systems problems, and
the appropriate remedy is to remove state management from the language model
entirely.

Two failure modes recur. The first is *epistemic drift*, in which an agent's belief
about the world diverges from reality because the agent reasons over its own
unverified outputs. The second is the *time-of-check-to-time-of-use* (TOCTOU) race,
in which the latency of an LLM call opens a wide window during which the perceived
state becomes stale before the agent acts.

This paper makes three contributions.

1. A decoupled architecture (Section 3) in which LLMs are blind operators over a
   single atomic-commit primitive, and in which conflict handling is an
   infrastructure policy rather than prompt engineering.
2. A safety result (Section 4): the CAC is free of collisions and lost updates,
   established by an exhaustive state-space checker and a TLA+ model and confirmed
   empirically across spatial, resource, and document domains.
3. A cost characterization (Section 5): we formalize the expensive-stochastic-oracle
   regime, derive a scaling relation, and measure when semantic repair reduces
   oracle cost, finding the benefit bounded, regime-dependent, and bimodal in planner
   capability.

Section 7 details the limitations; the contribution is a characterization of the
conditions under which semantic repair reduces oracle cost, not an unconditional
improvement.

## 2. Background and related work

**Wave-one multi-agent systems.** Systems such as ChatDev, MetaGPT, and Generative
Agents established LLM collaboration but lack formal concurrency control over shared
mutable state. They provide no causal ordering across dialogue chains, a
publish–subscribe message pool without version vectors, or per-agent isolated memory
that precludes shared manipulation altogether.

**Transactional agent frameworks.** Recent systems (2025–2026) add transaction-like
semantics: optimistic execution with compensating actions, Saga-style decomposition
with validation agents, versioned execution logs with localized repair, and
reinforcement-learned adaptive locking. We observe that, for state that can be
committed atomically, much of this machinery reduces to a single serializable commit:
optimistic compensation is unnecessary when nothing is applied until all resources
are secured, and multi-step rollback is unnecessary when multi-resource actions
commit all-or-nothing.

**Classical concurrency control.** Optimistic concurrency control, multiversion
concurrency control, and serializability are the foundation of our design. Our
contribution is not the mechanism but the regime: the transaction body is a slow,
costly, non-deterministic oracle, which alters the economics of aborting and
motivates the cost study in Section 5.

## 3. System design

The architecture comprises three tiers.

**Tier 1: authoritative state.** A versioned key–value store is the single source of
truth. Each cell carries the tuple `(occupant, object, terrain, version)`. The only
mutator is the Conditional Atomic Commit, executed as one serializable transaction:

```
CAC(read_set, preconditions, mutations):
  1. for (cell, v) in read_set:  if version(cell) != v:  return CONFLICT
  2. for p in preconditions:     if not holds(p):        return REJECTED
  3. for m in mutations:         apply(m); bump version(m.cell)
     return COMMITTED
```

Validating the read-set defeats TOCTOU, since a commit fails if anything the agent
observed has changed. Checking preconditions atomically at commit time guarantees
safety; for example, a target cell must still be empty at the instant of commit.
Multi-resource actions, such as pushing an object, commit all affected cells within a
single transaction, so there is nothing to compensate or roll back. No lock is held
across an oracle call.

**Tier 2: stateless coordination service.** A thin HTTP layer exposes perception
(`/state`) and actions (`/action/*`) over the CAC, mapping commit outcomes to status
codes: committed to 200, conflict to 409, and rejected to 422. Because all
correctness resides in the Tier-1 transaction, the service holds no business state
and is horizontally scalable.

**Tier 3: blind-operator agents.** Each agent executes a Perceive–Plan–Act–Reconcile
loop. It perceives a local window with versions, plans using an oracle (an LLM or a
deterministic mock), and submits an action tagged with the versions it observed. It
never observes other agents' reasoning and never handles a database error.

**Conflict policies.** On a rejected commit, the reconcile step applies a pluggable
policy. Under *replan*, the agent discards its plan and re-invokes the oracle on the
next iteration; this is the naive baseline. Under *semantic repair*, the agent falls
back, in code, to the lower-ranked candidates the oracle already produced, and
re-invokes the oracle only when these are exhausted.

## 4. Safety

**Formal verification.** We model the perceive/commit protocol in TLA+ with the
invariants `NoCollision` and `AllPresent`, and provide a dependency-free exhaustive
state-space checker that enumerates all interleavings for a small configuration. The
atomic-commit semantics explore 987 states with no invariant violation. A naive
check-then-act variant, which acts on the perceive-time snapshot without atomic
re-validation, produces a counterexample in which an agent is overwritten within 80
states. Atomicity at commit, rather than optimism or prompting, is therefore the
source of the guarantee.

**Empirical confirmation.** Across every experimental condition — more than forty
real-LLM runs over spatial (grid), resource-pool, and document domains with 2 to 24
agents — we observe no collisions or lost updates, as expected from a serializable
commit. An off-grid serializable read-modify-write workload, in which agents
concurrently increment shared document counters, confirms the absence of lost
updates: each counter equals the number of committed edits and equals the cell
version.

Safety is necessary but is not the differentiator, since any correct serializable
system attains it. The substantive question is cost.

## 5. Cost characterization

**Regime and scaling relation.** Let the contention intensity $\rho$ determine the
per-attempt commit probability $p = e^{-\rho}$. The expected number of oracle calls
per completed action is $1/p$ under replan and $1 + (1-q)(1-p)/p$ under repair, where
$q$ is the repair feasibility, i.e. the probability that a fallback succeeds. The
ratio tends to $1/(1-q)$ as contention grows, which suggests large savings. This
limit is not achieved in practice, because $p$ and $q$ are anti-correlated: when
conflicts are frequent (small $p$), free alternatives are scarce (small $q$).

**Spatial domain.** On dense grids (up to 12 agents on a 5×5 grid), the per-action
conflict rate remains low (approximately 3–7%) even at high occupancy, because agents
choose among several free neighbours. The resulting benefit is approximately 1.05×;
grids are a low-contention-intensity regime in which repair is of little value.

**Resource-scarce domain.** With $M$ shared resources, $N > M$ agents, and a hold
time (a dining-philosophers workload), contention is high. Repair benefits from two
mechanisms: *feasibility*, in which a fallback succeeds, and *amortization*, in which
repair attempts all $M$ alternatives the oracle already ranked per single call while
replan re-invokes the oracle per conflict. With a mock planner, the benefit scales
with $M$, from 1.0× at $M=2$ to approximately 2.4× at $M=8$–16.

**Effect of planner capability.** We sweep nine models from two families (Qwen2.5,
0.5–32B; Llama-3, 1–8B) at $M=8$ and $N \in \{8,16,24,32\}$ with six seeds. The
benefit is bimodal, exhibiting a capability threshold rather than a smooth trend:

| Regime | Models | replan/repair ($N=16$) | replan calls/action |
|---|---|---|---|
| Below threshold | Llama-3 1B; Qwen2.5 0.5/1.5/3/7B | 11–235× | 200–440 |
| Above threshold | Llama-3 3/8B; Qwen2.5 14/32B | 0.3–3× | 1–30 |

Below the threshold, naive replan re-proposes contested resources and thrashes,
incurring hundreds of calls per action; above it, replan re-plans competently and
repair offers little benefit, and is occasionally slightly detrimental at low
contention. The threshold is family-specific and is not a clean function of model
size: Llama crosses it between 1B and 3B, Qwen only by 14B, and Qwen2.5-7B is an
exception that continues to thrash. The governing variable is therefore the model's
behavior under contention, not its parameter count, and the order-of-magnitude
benefit is confined to the thrashing regime.

**Mechanism.** Probing each model's top-ranked choice across many resource states
indicates that most thrashing is attributable to occupancy-blindness: the smaller
models (Qwen2.5 at or below 3B, and Llama-3 1B) propose an already-held resource as
their top choice ($P(\text{held})$ between 0.33 and 0.48), which replan re-proposes
on every conflict. Qwen2.5-7B is an exception: it is occupancy-aware
($P(\text{held})=0.00$) yet still thrashes, which indicates a second, dynamic failure
mode — spin-waiting under near-saturation — that is not visible in static probes and
is discussed in Section 7.

**Robust effect.** Across all nine models and all contention levels, replan is
erratic and model-dependent (1.2–440 calls per action), whereas repair is low and
stable (approximately 1–17). Repair removes the catastrophic tail of naive replan and
renders coordination cost approximately independent of planner quality. Its practical
value is therefore insurance against weak or unpredictable planners: a small model
with repair coordinates at roughly the cost of a large model, and a large model
gains little.

## 6. Discussion

Three points follow. First, safety is a solved and decoupled problem: an atomic
commit suffices, prompt engineering is unnecessary, and locks held across inference
are actively harmful, since they serialize the slow oracle and induce queueing
blow-up. Second, the cost benefit of reusing the oracle's output is real but bounded,
governed by contention and by the number of alternatives, and capped by the $p$–$q$
anti-correlation. Third, the practical value of repair is robustness rather than peak
savings: it eliminates the pathological case in which a naive agent repeatedly
re-queries a deterministic model that returns the same blocked answer.

## 7. Limitations and threats to validity

- **The cost benefit does not generalize.** It is dependent on regime, on the number
  of alternatives, and on planner capability, and it is non-monotonic. The large
  values arise from a specific regime (mid-capability, deterministic planner,
  resource-scarce, with held resources).
- **The mechanism is classical.** Atomic commit and optimistic concurrency control
  are not novel; the contribution is the regime framing, the decoupling of safety
  from cognition, and the empirical characterization.
- **Scale and models are modest.** Experiments use small local models (0.5–32B) and
  small worlds (at most 24 agents and 16 resources). We do not claim results at
  production scale or with frontier models.
- **Baselines.** We compare repair against replan on a common substrate; we do not
  reimplement prior frameworks as baselines. A replan policy that reuses the ranked
  list is, in effect, repair.
- **Idealizations.** The analytic model assumes Poisson contention and constant $q$,
  whereas the measured $q$ declines with contention. Cost and throughput projections
  derived from public API pricing are illustrative, not measured at scale.
- **Replan magnitude is partly a timing artifact.** Under near-saturation, waiting
  agents spin-wait via replan, and the number of spins depends on plan latency
  relative to the resource hold time, and hence on cache-hit rate and model speed.
  The precise replan multipliers, especially for occupancy-aware thrashers such as
  Qwen2.5-7B, should be read as order-of-magnitude. The robust claims — stable repair
  cost, thrashing of occupancy-blind models, and erratic replan — do not depend on
  the precise magnitudes.

## 8. Conclusion

Treating LLM multi-agent coordination as concurrency control yields a verifiable
safety guarantee through a single atomic commit, with no reliance on prompting or on
locks held across inference. The cost of conflict handling, in the regime where the
transaction body is an expensive stochastic oracle, is more nuanced: semantic
repair, which reuses the alternatives the oracle already produced, provides a bounded
and capability-dependent benefit and most reliably stabilizes coordination cost
across models. We therefore present this work as a characterization of the conditions
under which semantic repair reduces oracle cost, rather than as an unconditional
improvement.

## Reproducibility

All code, the verification harness, and the experiment scripts are available at
`https://github.com/harishmukkapati/stochastic-cc`. Experiments run on local models
via Ollama (Qwen2.5 and Llama-3 instruction-tuned variants) at no API cost; runs use
fixed seeds, temperature 0, and a prompt cache for determinism. The repository's
`FINDINGS.md` records the full result log, including intermediate negative results.

```
python -m stochastic_cc.verify          # exhaustive safety check
python -m stochastic_cc.microbench      # grid (spatial) contention
python -m stochastic_cc.resource_bench  # resource-scarce contention
python -m stochastic_cc.capability      # capability curve, heatmap, scale
python -m stochastic_cc.diagnose        # thrash mechanism
pytest                                  # test suite (46 tests)
```
