"""Event/metrics schema -- the most important artifact in the project.

The whole Paper-C thesis hinges on the *repair feasibility* `q`: when a commit
conflicts, how often can the agent fix its action in code (cheap) vs. having to
re-invoke the oracle (expensive). That number must be *measured*, so every run
emits a structured event stream from which `q` (and oracle cost `L`, abort rate,
etc.) is derived.

Design rule: never break this schema. Everything downstream reads it.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class EventType(str, Enum):
    PERCEIVE = "perceive"             # agent read a window of state
    ORACLE_CALL = "oracle_call"       # an LLM invocation (data: latency_s, tokens)
    COMMIT_ATTEMPT = "commit_attempt" # a CAC was submitted
    COMMIT_RESULT = "commit_result"   # data: status = committed|conflict|rejected
    REPAIR_ATTEMPT = "repair_attempt" # tried to fix a conflict WITHOUT the oracle
    REPAIR_RESULT = "repair_result"   # data: success = bool   <-- this yields q
    TASK_DONE = "task_done"           # an agent completed a task (data: latency_s)


@dataclass
class Event:
    ts: float
    run_id: str
    agent_id: str
    type: str
    data: dict[str, Any] = field(default_factory=dict)


class MetricsLogger:
    """Thread-safe append-only event log. Writes JSONL and/or keeps events in memory."""

    def __init__(self, path: Optional[str] = None, run_id: str = "run", keep_in_memory: bool = True):
        self.run_id = run_id
        self._path = path
        self._fh = open(path, "a", encoding="utf-8") if path else None
        self._keep = keep_in_memory
        self.events: list[Event] = []
        self._lock = threading.Lock()

    def log(self, agent_id: str, etype: EventType, **data: Any) -> None:
        ev = Event(ts=time.time(), run_id=self.run_id, agent_id=agent_id,
                   type=etype.value if isinstance(etype, EventType) else str(etype), data=data)
        line = json.dumps(asdict(ev))
        with self._lock:
            if self._fh is not None:
                self._fh.write(line + "\n")
                self._fh.flush()
            if self._keep:
                self.events.append(ev)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def load_events(path: str) -> list[Event]:
    out: list[Event] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(Event(**json.loads(line)))
    return out


def summarize(events: list[Event]) -> dict[str, Any]:
    """Derive the headline metrics from an event stream.

    The key output is ``q`` = repair_success / repair_attempts.
    """
    def count(t: EventType) -> int:
        return sum(1 for e in events if e.type == t.value)

    commit_results = [e for e in events if e.type == EventType.COMMIT_RESULT.value]
    statuses = [e.data.get("status") for e in commit_results]
    committed = sum(1 for s in statuses if s == "committed")
    conflicts = sum(1 for s in statuses if s == "conflict")
    rejected = sum(1 for s in statuses if s == "rejected")

    repair_attempts = count(EventType.REPAIR_ATTEMPT)
    repair_results = [e for e in events if e.type == EventType.REPAIR_RESULT.value]
    repair_success = sum(1 for e in repair_results if e.data.get("success"))

    oracle_events = [e for e in events if e.type == EventType.ORACLE_CALL.value]
    oracle_calls = len(oracle_events)
    latencies = [e.data.get("latency_s") for e in oracle_events if e.data.get("latency_s") is not None]
    tokens = [e.data.get("tokens") for e in oracle_events if e.data.get("tokens") is not None]

    tasks_done = count(EventType.TASK_DONE)
    task_latencies = [e.data.get("latency_s") for e in events
                      if e.type == EventType.TASK_DONE.value and e.data.get("latency_s") is not None]

    def mean(xs):
        return float(sum(xs) / len(xs)) if xs else 0.0

    failures = conflicts + rejected
    return {
        "q": (repair_success / repair_attempts) if repair_attempts else None,
        "repair_attempts": repair_attempts,
        "repair_success": repair_success,
        "commit_attempts": len(commit_results),
        "committed": committed,
        "conflicts": conflicts,
        "rejected": rejected,
        "abort_rate": (failures / len(commit_results)) if commit_results else 0.0,
        "oracle_calls": oracle_calls,
        "oracle_calls_per_task": (oracle_calls / tasks_done) if tasks_done else None,
        "mean_oracle_latency_s": mean(latencies),   # this is the measured L
        "mean_tokens_per_call": mean(tokens),
        "tasks_done": tasks_done,
        "mean_task_latency_s": mean(task_latencies),
    }
