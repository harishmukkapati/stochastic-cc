"""Concurrent property tests for the Conditional Atomic Commit.

These prove the safety guarantee the whole system rests on -- under genuine
thread concurrency: no two agents ever occupy a cell, stale reads are rejected
(no TOCTOU), and multi-cell actions are all-or-nothing.
"""

import random
import threading

from stochastic_cc.core.store import SQLiteStore, build_move, build_push
from stochastic_cc.core.types import CommitStatus, Mutation, Precondition


def make_store(tmp_path, w, h):
    s = SQLiteStore(str(tmp_path / "t.db"))
    s.reset(w, h)
    return s


def test_single_cell_mutual_exclusion(tmp_path):
    """N threads race to claim one empty cell -> exactly one wins."""
    s = make_store(tmp_path, 5, 5)
    coord = (2, 2)
    n = 24
    seen_version = s.get_cell(coord).version
    results: list[CommitStatus] = []
    lock = threading.Lock()
    barrier = threading.Barrier(n)

    def worker(tid):
        barrier.wait()  # maximize the race
        r = s.conditional_atomic_commit(
            read_set={coord: seen_version},
            preconditions=[Precondition(coord, "occupant", "is_none")],
            mutations=[Mutation(coord, {"occupant": f"a{tid}"})],
        )
        with lock:
            results.append(r.status)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(r == CommitStatus.COMMITTED for r in results) == 1
    assert s.get_cell(coord).occupant is not None
    assert s.get_cell(coord).version == seen_version + 1  # exactly one mutation applied


def test_concurrent_moves_preserve_invariants(tmp_path):
    """Many agents move concurrently for many steps; core invariants must hold."""
    w = h = 6
    s = make_store(tmp_path, w, h)
    agents = {f"a{i}": (i, 0) for i in range(5)}
    for a, c in agents.items():
        s.set_cell(c, occupant=a)

    pos = dict(agents)
    pos_lock = threading.Lock()
    successes = [0]

    def all_versions():
        return sum(s.get_cell((x, y)).version for x in range(w) for y in range(h))

    v0 = all_versions()

    def worker(a):
        rng = random.Random(hash(a) & 0xFFFF)
        for _ in range(150):
            with pos_lock:
                ox, oy = pos[a]
            dx, dy = rng.choice([(0, 1), (0, -1), (1, 0), (-1, 0)])
            tx, ty = ox + dx, oy + dy
            if not (0 <= tx < w and 0 <= ty < h):
                continue
            origin, target = (ox, oy), (tx, ty)
            versions = {origin: s.get_cell(origin).version, target: s.get_cell(target).version}
            rs, pc, mu = build_move(a, origin, target, versions)
            r = s.conditional_atomic_commit(rs, pc, mu)
            if r.status == CommitStatus.COMMITTED:
                with pos_lock:
                    pos[a] = target
                    successes[0] += 1

    threads = [threading.Thread(target=worker, args=(a,)) for a in agents]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    occupants = [s.get_cell((x, y)).occupant for x in range(w) for y in range(h)]
    present = [o for o in occupants if o is not None]
    # invariant 1: every agent present exactly once, no cell double-occupied
    assert sorted(present) == sorted(agents.keys())
    # invariant 2: each successful move bumps exactly two versions (origin + target)
    assert all_versions() - v0 == 2 * successes[0]
    # sanity: agents actually moved under contention
    assert successes[0] > 0


def test_stale_read_is_conflict_not_corruption(tmp_path):
    """A commit against an out-of-date version is rejected as CONFLICT."""
    s = make_store(tmp_path, 3, 3)
    target = (1, 1)
    stale = s.get_cell(target).version
    # someone else changes the cell in between
    s.conditional_atomic_commit(
        read_set={target: stale},
        preconditions=[Precondition(target, "occupant", "is_none")],
        mutations=[Mutation(target, {"occupant": "first"})],
    )
    # our commit still believes the old version -> must conflict, must not overwrite
    r = s.conditional_atomic_commit(
        read_set={target: stale},
        preconditions=[Precondition(target, "occupant", "is_none")],
        mutations=[Mutation(target, {"occupant": "second"})],
    )
    assert r.status == CommitStatus.CONFLICT
    assert s.get_cell(target).occupant == "first"


def test_push_is_atomic_all_or_nothing(tmp_path):
    """Push commits all three cells together; if any precondition fails, nothing changes."""
    s = make_store(tmp_path, 4, 4)
    agent_cell, box_cell, dest = (1, 1), (1, 2), (1, 3)
    s.set_cell(agent_cell, occupant="A")
    s.set_cell(box_cell, obj="box1")

    versions = {c: s.get_cell(c).version for c in (agent_cell, box_cell, dest)}
    rs, pc, mu = build_push("A", agent_cell, box_cell, dest, "box1", versions)
    r = s.conditional_atomic_commit(rs, pc, mu)
    assert r.status == CommitStatus.COMMITTED
    assert s.get_cell(agent_cell).occupant is None
    assert s.get_cell(box_cell).occupant == "A" and s.get_cell(box_cell).obj is None
    assert s.get_cell(dest).obj == "box1"

    # now a push into a blocked destination must change nothing
    s.set_cell((2, 2), obj="box2")
    s.set_cell((2, 1), occupant="A2")
    versions = {c: s.get_cell(c).version for c in ((2, 1), (2, 2), (2, 0))}
    s.set_cell((2, 0), occupant="C")  # blocked dest
    versions[(2, 0)] = s.get_cell((2, 0)).version
    rs, pc, mu = build_push("A2", (2, 1), (2, 2), (2, 0), "box2", versions)
    before = (s.get_cell((2, 1)).occupant, s.get_cell((2, 2)).obj)
    r = s.conditional_atomic_commit(rs, pc, mu)
    assert r.status == CommitStatus.REJECTED
    assert (s.get_cell((2, 1)).occupant, s.get_cell((2, 2)).obj) == before  # unchanged
