"""Safety generality: serializable read-modify-write on a shared 'document'.

A non-spatial workload on the same CAC substrate. Many agents concurrently
increment shared document-section counters via optimistic read-modify-write
(read value+version, increment, commit only if the version is unchanged). The
safety property is *no lost updates*: every committed increment is reflected, so
the final counter equals the number of successful commits and equals the cell's
version. Demonstrates the atomic commit guarantees consistency off the grid.
"""

import threading

from stochastic_cc.core.store import SQLiteStore
from stochastic_cc.core.types import CommitStatus, Mutation, Precondition


def make_store(tmp_path, sections):
    s = SQLiteStore(str(tmp_path / "doc.db"))
    s.reset(sections, 1)
    for i in range(sections):
        s.set_cell((i, 0), obj="0")  # counter starts at 0
    return s


def test_concurrent_read_modify_write_has_no_lost_updates(tmp_path):
    sections = 3
    store = make_store(tmp_path, sections)
    n_agents = 8
    edits_per_agent = 40
    committed = [0] * n_agents
    import random

    def worker(a):
        rng = random.Random(a)
        for _ in range(edits_per_agent):
            sec = (rng.randrange(sections), 0)
            while True:  # retry until this edit lands (OCC)
                cell = store.get_cell(sec)
                value = int(cell.obj)
                r = store.conditional_atomic_commit(
                    read_set={sec: cell.version},
                    preconditions=[Precondition(sec, "obj", "eq", str(value))],
                    mutations=[Mutation(sec, {"obj": str(value + 1)})],
                )
                if r.status == CommitStatus.COMMITTED:
                    committed[a] += 1
                    break
                # conflict: someone else edited -> re-read and retry (no lost update)

    threads = [threading.Thread(target=worker, args=(a,)) for a in range(n_agents)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total_committed = sum(committed)
    assert total_committed == n_agents * edits_per_agent  # every edit eventually landed
    # no lost updates: sum of counters == total successful commits
    final_sum = sum(int(store.get_cell((i, 0)).obj) for i in range(sections))
    assert final_sum == total_committed
    # each section's counter equals its version (one bump per committed edit)
    for i in range(sections):
        c = store.get_cell((i, 0))
        assert int(c.obj) == c.version
