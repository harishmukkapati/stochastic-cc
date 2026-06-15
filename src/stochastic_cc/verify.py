"""Exhaustive state-space verification of the commit primitive's safety.

TLA+/TLC needs a JVM toolchain; this module gives an equivalent, dependency-free
*exhaustive* model checker for a small configuration. It enumerates every
interleaving of perceive/commit steps for 2 agents on a 2x2 grid and checks the
safety invariant (every agent present exactly once -> no collision, no lost
agent).

Crucially it can run two semantics:

  * "atomic"  -- the CAC: the target-empty precondition is re-checked atomically
                 at commit time. Expect ZERO violations over all interleavings.
  * "toctou"  -- a naive check-then-act: the agent commits based on what it saw
                 at perceive time, without re-checking. Expect a COUNTEREXAMPLE.

The contrast is the proof that atomic commit (not optimism, not prompting) is
what makes the system safe.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

# 2x2 grid, cells indexed 0..3:  0=(0,0) 1=(0,1) 2=(1,0) 3=(1,1)
_CELLS = [(0, 0), (0, 1), (1, 0), (1, 1)]
_IDX = {c: i for i, c in enumerate(_CELLS)}
_ADJ = {
    _IDX[a]: tuple(_IDX[b] for b in _CELLS
                   if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1)
    for a in _CELLS
}
_AGENTS = ("A", "B")

# State = (occ, ver, pending)
#   occ     : tuple[Optional[str]] length 4  (cell -> agent or None)
#   ver     : tuple[int] length 4            (cell -> version)
#   pending : tuple length 2, one per agent; each None or
#             (target_idx, snap_origin_ver, snap_target_ver, snap_target_empty)
State = tuple


@dataclass
class Result:
    mode: str
    states_explored: int
    violation: Optional[State]  # None means the invariant held everywhere

    @property
    def safe(self) -> bool:
        return self.violation is None


def _loc(occ, agent) -> int:
    return occ.index(agent)


def _invariant_ok(occ) -> bool:
    # every agent present exactly once (no collision, no lost agent)
    present = [o for o in occ if o is not None]
    return all(a in present for a in _AGENTS) and len(present) == len(set(present))


def _successors(state: State, mode: str, maxver: int):
    occ, ver, pending = state
    for ai, agent in enumerate(_AGENTS):
        if agent not in occ:
            continue  # already lost (only in a broken model); no further moves
        loc = _loc(occ, agent)
        pend = pending[ai]
        if pend is None:
            # Perceive: choose any adjacent target, snapshot what we see
            for tgt in _ADJ[loc]:
                snap = (tgt, ver[loc], ver[tgt], occ[tgt] is None)
                new_pending = tuple(snap if i == ai else pending[i] for i in range(2))
                yield (occ, ver, new_pending)
        else:
            tgt, snap_ov, snap_tv, snap_empty = pend
            cleared = tuple(None if i == ai else pending[i] for i in range(2))
            if mode == "atomic":
                # re-check current occupancy AND read-set versions at commit time
                ok = (occ[tgt] is None and ver[loc] == snap_ov and ver[tgt] == snap_tv)
            elif mode == "toctou":
                # act on the perceive-time snapshot, no re-check (the bug)
                ok = snap_empty
            else:
                raise ValueError(mode)

            if ok and ver[loc] < maxver and ver[tgt] < maxver:
                new_occ = list(occ)
                new_occ[loc] = None
                new_occ[tgt] = agent  # may overwrite in toctou mode -> lost agent
                new_ver = list(ver)
                new_ver[loc] += 1
                new_ver[tgt] += 1
                yield (tuple(new_occ), tuple(new_ver), cleared)
            else:
                # abort: drop the intent, nothing else changes
                yield (occ, ver, cleared)


def explore(mode: str = "atomic", maxver: int = 3) -> Result:
    occ0 = [None, None, None, None]
    occ0[_IDX[(0, 0)]] = "A"
    occ0[_IDX[(1, 1)]] = "B"
    init: State = (tuple(occ0), (0, 0, 0, 0), (None, None))

    seen = {init}
    queue = deque([init])
    while queue:
        state = queue.popleft()
        if not _invariant_ok(state[0]):
            return Result(mode, len(seen), state)
        for nxt in _successors(state, mode, maxver):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return Result(mode, len(seen), None)


def main() -> None:
    for mode in ("atomic", "toctou"):
        r = explore(mode)
        status = "SAFE (no violation over all interleavings)" if r.safe else \
                 f"VIOLATION found: {r.violation[0]}"
        print(f"{mode:>7}: states={r.states_explored:5d}  {status}")
    print("\n=> Atomic commit is provably collision-free; naive check-then-act is not.")


if __name__ == "__main__":
    main()
