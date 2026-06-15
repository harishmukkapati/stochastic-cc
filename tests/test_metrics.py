"""Tests for the event schema and the q-extraction pipeline."""

from stochastic_cc.core.metrics import EventType, MetricsLogger, load_events, summarize


def test_q_is_computed_from_repair_events(tmp_path):
    log = MetricsLogger(path=str(tmp_path / "events.jsonl"), run_id="t")

    # one task: oracle call, conflict, repair succeeds, commit, done
    log.log("A", EventType.ORACLE_CALL, latency_s=2.0, tokens=1500)
    log.log("A", EventType.COMMIT_ATTEMPT)
    log.log("A", EventType.COMMIT_RESULT, status="conflict")
    log.log("A", EventType.REPAIR_ATTEMPT)
    log.log("A", EventType.REPAIR_RESULT, success=True)
    log.log("A", EventType.COMMIT_RESULT, status="committed")
    log.log("A", EventType.TASK_DONE, latency_s=2.3)

    # another task: conflict, repair fails -> re-invoke oracle, then commit
    log.log("B", EventType.ORACLE_CALL, latency_s=3.0, tokens=1500)
    log.log("B", EventType.COMMIT_RESULT, status="conflict")
    log.log("B", EventType.REPAIR_ATTEMPT)
    log.log("B", EventType.REPAIR_RESULT, success=False)
    log.log("B", EventType.ORACLE_CALL, latency_s=2.0, tokens=1500)
    log.log("B", EventType.COMMIT_RESULT, status="committed")
    log.log("B", EventType.TASK_DONE, latency_s=5.5)
    log.close()

    s = summarize(log.events)
    assert s["repair_attempts"] == 2
    assert s["repair_success"] == 1
    assert s["q"] == 0.5                      # the decisive variable
    assert s["oracle_calls"] == 3
    assert s["committed"] == 2
    assert s["conflicts"] == 2
    assert s["tasks_done"] == 2
    assert abs(s["mean_oracle_latency_s"] - (2.0 + 3.0 + 2.0) / 3) < 1e-9

    # round-trips through JSONL identically
    reloaded = summarize(load_events(str(tmp_path / "events.jsonl")))
    assert reloaded["q"] == 0.5


def test_q_is_none_without_repair_attempts():
    log = MetricsLogger(run_id="t")
    log.log("A", EventType.COMMIT_RESULT, status="committed")
    assert summarize(log.events)["q"] is None
