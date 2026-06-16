# stochastic-cc

**Concurrency control for LLM multi-agent systems, treated as a distributed-systems
problem rather than a prompting problem.**

This repository accompanies the preprint *"Don't Lock the Oracle: Atomic Commits and
Semantic Repair for LLM Multi-Agent Coordination"* ([`paper/preprint.pdf`](paper/preprint.pdf),
source in [`paper/preprint.tex`](paper/preprint.tex)). The full result log, including
intermediate negative results, is in [`FINDINGS.md`](FINDINGS.md).

## Thesis

When multiple LLM agents act on shared state (grids, resource pools, documents), the
failures — collisions, lost updates, deadlock — are concurrency-control problems.
They are solved cleanly by a single **Conditional Atomic Commit (CAC)**, a
serializable transaction over a versioned store, with LLMs reduced to *blind
operators* that perceive and act only through it. Prompt engineering is unnecessary;
holding locks across inference is harmful.

## What the experiments found (honest summary)

1. **Safety is solved and decoupled.** The CAC is collision-/lost-update-free, proven
   by an exhaustive state-space checker and a TLA+ model, and confirmed by **0
   collisions across 40+ real-LLM runs in three domains**. A naive check-then-act
   variant fails (counterexample found). Atomicity at commit — not prompting — is the
   guarantee.

2. **The cost benefit of "semantic repair" (reusing the oracle's ranked
   alternatives instead of re-asking) is conditional, not a uniform win.** It is
   bounded (contention and repair-feasibility are anti-correlated) and **bimodal in
   planner capability**: below a capability threshold, naive replan thrashes
   (200–440 oracle calls/action) and repair saves 1–2 orders of magnitude; above it,
   repair is ~1–3×. The threshold is family-specific, not a clean function of size.

3. **The robust effect is that repair acts as catastrophe-insurance.** Across nine
   models (Qwen2.5 0.5–32B, Llama-3 1–8B), replan cost is erratic (1.2–440
   calls/action) while repair cost is low and stable (~1–17). Repair makes
   coordination cost roughly independent of planner quality; a small model with
   repair coordinates at about the cost of a large one.

Most thrashing is explained by *occupancy-blindness* (weak models propose
already-held resources); Qwen2.5-7B is a flagged dynamic anomaly. See `FINDINGS.md`
and the limitations in the paper for the full, honest picture.

## Architecture

```
core/    types · store (versioned CP store + Conditional Atomic Commit) ·
         metrics (q pipeline) · engine (shared perceive/commit)
service/ stateless FastAPI: /state, /action/{move,push} over the CAC
env/     seeded contention testbed (scatter / crossing / bottleneck grids)
agent/   blind-operator loop · MockPlanner · OllamaPlanner · replan/repair
spec/    CAC.tla (TLA+ model) + how to model-check
top-level scripts:
  analytic.py / sim.py / experiments.py  cost-model kill-switch
  microbench.py        forced grid contention
  resource_bench.py    resource-scarce (dining-philosophers) domain
  capability.py        capability curve, contention heatmap, scale sweep
  diagnose.py          thrash-mechanism diagnostic
  verify.py            exhaustive safety checker
```

## Reproduce

Experiments run on local models via [Ollama](https://ollama.com) at **no API cost**,
with fixed seeds, `temperature=0`, and a prompt cache for determinism.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # test suite (46 tests)

python -m stochastic_cc.verify           # exhaustive safety check (no LLM)
python -m stochastic_cc.experiments      # cost-model figures (no LLM)

# LLM experiments (requires `ollama` + pulled models, e.g. qwen2.5:7b-instruct)
python -m stochastic_cc.microbench --planner llm --model qwen2.5:7b-instruct
python -m stochastic_cc.resource_bench --planner llm --model qwen2.5:7b-instruct \
    --resources 8 --agents 8,16,24 --seeds 3 --claims 8 --hold 0.01
python -m stochastic_cc.capability       # full capability campaign (multi-model)
python -m stochastic_cc.diagnose         # thrash mechanism
```

Run the coordination service:

```bash
uvicorn --factory stochastic_cc.service.app:make_default_app
```

## Status

This is an independent preprint and research artifact. The mechanism (optimistic
concurrency control + atomic commit) is classical; the contributions are the regime
framing (an expensive stochastic oracle as the transaction body), the decoupling of
safety from cognition, and the empirical characterization of when semantic repair
helps. See the paper's limitations section for scope and caveats.
