"""Integration tests for the coordination service (via FastAPI TestClient).

Validates the HTTP contract and that the OCC semantics survive the network
boundary: stale-read actions get 409, and concurrent contenders never both
commit (0 collisions through the API).
"""

import threading

import pytest
from fastapi.testclient import TestClient

from stochastic_cc.core.metrics import EventType, MetricsLogger, summarize
from stochastic_cc.core.store import SQLiteStore
from stochastic_cc.service.app import create_app


@pytest.fixture
def client(tmp_path):
    store = SQLiteStore(str(tmp_path / "svc.db"))
    store.reset(6, 6)
    metrics = MetricsLogger(run_id="test")
    app = create_app(store, metrics, radius=1)
    c = TestClient(app)
    c.app.state.store = store          # expose for assertions
    c.app.state.metrics = metrics
    return c


def _vkey(x, y):
    return f"{x},{y}"


def test_perceive_returns_window_and_versions(client):
    store = client.app.state.store
    store.set_cell((2, 2), occupant="A")

    r = client.get("/state/A")
    assert r.status_code == 200
    body = r.json()
    assert body["position"] == [2, 2]
    coords = {(c["x"], c["y"]) for c in body["cells"]}
    assert (2, 2) in coords and (2, 3) in coords  # 3x3 window present
    assert all("version" in c for c in body["cells"])


def test_unknown_agent_is_404(client):
    assert client.get("/state/ghost").status_code == 404


def test_move_commit_then_conflict_on_stale_read(client):
    store = client.app.state.store
    store.set_cell((2, 2), occupant="A")
    store.set_cell((3, 3), occupant="B")

    # both perceive the same empty target (2,3) at the same version
    vt = store.get_cell((2, 3)).version
    va = store.get_cell((2, 2)).version
    vb = store.get_cell((3, 3)).version

    ok = client.post("/action/move", json={
        "agent_id": "A", "origin": [2, 2], "target": [2, 3],
        "versions": {_vkey(2, 2): va, _vkey(2, 3): vt},
    })
    assert ok.status_code == 200
    assert ok.json()["status"] == "committed"

    # B still believes (2,3) is empty at the old version -> 409 conflict, no overwrite
    conflict = client.post("/action/move", json={
        "agent_id": "B", "origin": [3, 3], "target": [2, 3],
        "versions": {_vkey(3, 3): vb, _vkey(2, 3): vt},
    })
    assert conflict.status_code == 409
    assert conflict.json()["status"] == "conflict"
    assert store.get_cell((2, 3)).occupant == "A"


def test_concurrent_contenders_through_api_zero_collisions(client):
    """Many agents race for the same target via HTTP -> exactly one 200."""
    store = client.app.state.store
    n = 12
    # place agents around the grid edges, all targeting (3, 3)
    placements = [(0, 0), (0, 5), (5, 0), (5, 5), (0, 3), (3, 0),
                  (5, 3), (3, 5), (1, 0), (0, 1), (4, 5), (5, 4)][:n]
    for i, c in enumerate(placements):
        store.set_cell(c, occupant=f"a{i}")
    target = (3, 3)
    vt = store.get_cell(target).version

    statuses: list[int] = []
    lock = threading.Lock()
    barrier = threading.Barrier(n)

    def worker(i, origin):
        vo = store.get_cell(origin).version
        barrier.wait()
        r = client.post("/action/move", json={
            "agent_id": f"a{i}", "origin": list(origin), "target": list(target),
            "versions": {_vkey(*origin): vo, _vkey(*target): vt},
        })
        with lock:
            statuses.append(r.status_code)

    threads = [threading.Thread(target=worker, args=(i, placements[i])) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert statuses.count(200) == 1                      # exactly one commit
    assert all(s in (200, 409) for s in statuses)        # others cleanly conflicted
    assert store.get_cell(target).occupant is not None   # someone owns it


def test_push_over_http_is_atomic(client):
    store = client.app.state.store
    store.set_cell((1, 1), occupant="A")
    store.set_cell((1, 2), obj="box1")
    versions = {_vkey(1, 1): store.get_cell((1, 1)).version,
                _vkey(1, 2): store.get_cell((1, 2)).version,
                _vkey(1, 3): store.get_cell((1, 3)).version}
    r = client.post("/action/push", json={
        "agent_id": "A", "agent_cell": [1, 1], "box_cell": [1, 2], "dest": [1, 3],
        "box_id": "box1", "versions": versions,
    })
    assert r.status_code == 200
    assert store.get_cell((1, 2)).occupant == "A"
    assert store.get_cell((1, 3)).obj == "box1"


def test_metrics_events_emitted(client):
    store = client.app.state.store
    metrics = client.app.state.metrics
    store.set_cell((2, 2), occupant="A")
    client.get("/state/A")
    client.post("/action/move", json={
        "agent_id": "A", "origin": [2, 2], "target": [2, 3],
        "versions": {_vkey(2, 2): store.get_cell((2, 2)).version,
                     _vkey(2, 3): store.get_cell((2, 3)).version},
    })
    types = {e.type for e in metrics.events}
    assert EventType.PERCEIVE.value in types
    assert EventType.COMMIT_ATTEMPT.value in types
    assert EventType.COMMIT_RESULT.value in types
    assert summarize(metrics.events)["committed"] == 1
