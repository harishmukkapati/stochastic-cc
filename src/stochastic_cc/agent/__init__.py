"""Blind-operator agents (Tier 3).

Agents perceive a window, plan via an oracle (mock or LLM), act through the
engine, and reconcile conflicts with a pluggable policy (replan vs. semantic
repair). They never see another agent's reasoning and never handle a DB error;
all coordination is an infrastructure invariant.
"""

from .client import LocalClient
from .llm_planner import OllamaPlanner, PromptCache
from .loop import RunResult, run_agent, run_scenario
from .planner import MockPlanner, PlanResult, Planner

__all__ = [
    "LocalClient", "Planner", "MockPlanner", "PlanResult",
    "OllamaPlanner", "PromptCache",
    "run_agent", "run_scenario", "RunResult",
]
