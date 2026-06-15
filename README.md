# stochastic-cc

Cost-model simulation for **concurrency control when the transaction body is an
expensive, slow, stochastic oracle** (i.e. an LLM call).

This repo currently contains only the **kill-switch experiment**: a parameterized
model that asks *one* question before any system is built:

> When aborts are expensive (each retry costs a multi-second, paid LLM
> invocation), does the **optimal coordination policy change with contention**,
> and does an abort-cost-aware policy beat the simple ones?

If yes -> there is a real research contribution and it's worth building the
full system. If the curves are monotone / obvious -> stop.

## The model in one paragraph

The LLM is removed and replaced by three numbers: an oracle cost per plan
(`tokens_per_plan` x `price_per_token`), a plan latency `L`, and a code-level
repair success probability `q`. Agents contend for shared resources; the
contention intensity `rho` controls the Time-of-Check-to-Time-of-Use window in
which a peer can invalidate a plan. We compare four policies on **cost per
completed task** = dollars(oracle calls) + `alpha` x latency:

| Policy | On conflict |
|---|---|
| `optimistic_replan` | discard plan, re-invoke the oracle (pay again) |
| `optimistic_repair` | patch in code (succeeds w.p. `q`); else re-invoke |
| `pessimistic_reserve` | reserve before planning; never waste an oracle call, but pay coordination + queueing latency |
| `cost_aware` (ours) | pick, per contention level, the cheaper of the above |

## Two deliverables

1. **Closed-form** curves (`analytic.py`) — clean, deterministic, the "money figure".
2. **Event-driven Monte Carlo** (`sim.py`) — contention/TOCTOU emerges from agent
   dynamics; corroborates the closed form.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m stochastic_cc.experiments        # writes results/*.png, prints VERDICT
```

The console prints a PASS/FAIL verdict: PASS iff a crossover exists (optimistic
wins at low contention, pessimistic at high) — the precondition for the paper.

## Layout

```
src/stochastic_cc/
  analytic.py      closed-form policy costs + crossover detection
  sim.py           event-driven Monte Carlo simulator
  experiments.py   sweeps, figure generation, verdict
```
