# Formal verification

Two complementary artifacts establish that the Conditional Atomic Commit (CAC)
is safe (no collisions / no lost agents) under arbitrary interleavings.

## 1. `CAC.tla` — TLA+ specification (formal model)

The authoritative formal model: agents `Perceive` (snapshot versions) then
`Commit` (atomically re-validate the read-set and the target-empty precondition).
Safety invariants: `NoCollision`, `AllPresent`, `TypeOK`.

To model-check with TLC (requires a JDK + `tla2tools.jar`):

```bash
# fix a small topology in a .cfg, e.g. 2 agents on a 2x2 grid, MaxVer = 3
java -cp tla2tools.jar tlc2.TLC -config CAC.cfg CAC.tla
```

## 2. `stochastic_cc.verify` — exhaustive checker (no JVM required)

A dependency-free exhaustive state-space search of the *same* model, runnable in
CI:

```bash
python -m stochastic_cc.verify
```

It checks two semantics and prints the contrast:

- **`atomic`** (the CAC): re-checks occupancy + read-set versions at commit
  time → **safe over all interleavings** (~987 states for 2 agents / 2x2 grid).
- **`toctou`** (naive check-then-act): commits on the perceive-time snapshot →
  **a counterexample is found** (an agent is overwritten / lost).

This is the key result: atomicity at commit — not optimism and not prompting —
is what makes coordination safe. The unit tests in `tests/test_verify.py` assert
both outcomes.
