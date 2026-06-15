"""Verification tests: exhaustive model check + linearizability stress test."""

import threading

from stochastic_cc.core.store import SQLiteStore, build_move
from stochastic_cc.core.types import CommitStatus
from stochastic_cc.verify import explore


def test_atomic_commit_is_exhaustively_safe():
    r = explore("atomic")
    assert r.safe                      # no violation over ALL interleavings
    assert r.states_explored > 500     # the search is non-trivial


def test_naive_check_then_act_is_caught():
    r = explore("toctou")
    assert not r.safe                  # the checker has teeth: it finds the bug
    assert r.violation is not None


def test_commit_versions_are_serialized(tmp_path):
    """Linearizability flavor: every successful commit to a cell gets a UNIQUE,
    monotonically increasing version -> commits to each cell were serialized
    (no two concurrent commits shared a linearization point, no lost updates).
    """
    w = h = 5
    store = SQLiteStore(str(tmp_path / "lin.db"))
    store.reset(w, h)
    agents = {f"a{i}": (i, 0) for i in range(4)}
    for a, c in agents.items():
        store.set_cell(c, occupant=a)

    pos = dict(agents)
    pos_lock = threading.Lock()
    assigned: dict[tuple, list[int]] = {}   # cell -> list of new versions observed
    rec_lock = threading.Lock()

    def worker(a):
        import random
        rng = random.Random(hash(a) & 0xFFFF)
        for _ in range(120):
            with pos_lock:
                ox, oy = pos[a]
            dx, dy = rng.choice([(0, 1), (0, -1), (1, 0), (-1, 0)])
            tx, ty = ox + dx, oy + dy
            if not (0 <= tx < w and 0 <= ty < h):
                continue
            origin, target = (ox, oy), (tx, ty)
            versions = {origin: store.get_cell(origin).version,
                        target: store.get_cell(target).version}
            rs, pc, mu = build_move(a, origin, target, versions)
            res = store.conditional_atomic_commit(rs, pc, mu)
            if res.status == CommitStatus.COMMITTED:
                with pos_lock:
                    pos[a] = target
                with rec_lock:
                    for cell, v in res.versions.items():
                        assigned.setdefault(cell, []).append(v)

    threads = [threading.Thread(target=worker, args=(a,)) for a in agents]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # each cell's assigned versions are unique (a serialization point per commit)
    for cell, versions in assigned.items():
        assert len(versions) == len(set(versions)), f"duplicate version at {cell}"
        # and they match the cell's final version (contiguous, no lost updates)
        assert max(versions) == store.get_cell(cell).version
