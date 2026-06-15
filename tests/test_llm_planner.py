"""Tests for OllamaPlanner prompt/parse/cache logic (HTTP call stubbed)."""

from stochastic_cc.agent.llm_planner import OllamaPlanner, PromptCache
from stochastic_cc.core.engine import Observation
from stochastic_cc.core.types import Cell


def make_obs(position, occupied=(), walls=(), w=5, h=5, agent="A"):
    """3x3 window around position with optional occupied/wall neighbors."""
    px, py = position
    cells = {}
    for x in range(px - 1, px + 2):
        for y in range(py - 1, py + 2):
            if not (0 <= x < w and 0 <= y < h):
                continue
            occ = agent if (x, y) == position else (
                "other" if (x, y) in occupied else None)
            terr = "wall" if (x, y) in walls else "floor"
            cells[(x, y)] = Cell(x, y, occ, None, terr, 0)
    return Observation(agent, position, cells)


def _stub(response, latency=1.5, tokens=10):
    calls = {"n": 0}

    def gen(prompt):
        calls["n"] += 1
        return {"response": response, "latency_s": latency, "tokens": tokens}

    return gen, calls


def test_parses_ranked_moves_and_records_cost():
    gen, _ = _stub('{"moves": [[3,2],[2,3]]}')
    planner = OllamaPlanner(5, 5, generate_fn=gen)
    obs = make_obs((2, 2))
    plan = planner.plan(obs, goal=(4, 2))
    assert plan.candidates[0] == (3, 2)
    assert (2, 3) in plan.candidates
    assert plan.latency_s == 1.5 and plan.tokens == 10


def test_filters_illegal_moves():
    # model suggests a wall, an occupied cell, and a non-adjacent cell; all dropped
    gen, _ = _stub('{"moves": [[2,1],[3,2],[0,0]]}')  # (2,1) wall, (3,2) ok, (0,0) not adjacent
    planner = OllamaPlanner(5, 5, generate_fn=gen)
    obs = make_obs((2, 2), walls=[(2, 1)])
    plan = planner.plan(obs, goal=(4, 2))
    assert (2, 1) not in plan.candidates       # wall removed
    assert (0, 0) not in plan.candidates       # non-adjacent removed
    assert (3, 2) in plan.candidates


def test_fallback_on_garbage_output():
    gen, _ = _stub("the model rambled and produced no json")
    planner = OllamaPlanner(5, 5, generate_fn=gen)
    obs = make_obs((2, 2))
    plan = planner.plan(obs, goal=(4, 2))
    # fallback = free neighbours ranked by manhattan distance to goal
    assert plan.candidates[0] == (3, 2)
    assert len(plan.candidates) == 4


def test_cache_avoids_second_call_but_keeps_cost():
    gen, calls = _stub('{"moves": [[3,2]]}', latency=2.0, tokens=7)
    cache = PromptCache()
    planner = OllamaPlanner(5, 5, generate_fn=gen, cache=cache)
    obs = make_obs((2, 2))
    p1 = planner.plan(obs, goal=(4, 2))
    p2 = planner.plan(obs, goal=(4, 2))
    assert calls["n"] == 1                      # second plan served from cache
    assert p2.latency_s == 2.0 and p2.tokens == 7   # cost still reported on hit
    assert p1.candidates == p2.candidates


def test_cache_roundtrip_to_disk(tmp_path):
    path = str(tmp_path / "cache.json")
    gen, calls = _stub('{"moves": [[3,2]]}')
    cache = PromptCache(path)
    planner = OllamaPlanner(5, 5, generate_fn=gen, cache=cache)
    planner.plan(make_obs((2, 2)), goal=(4, 2))
    cache.save()

    gen2, calls2 = _stub('{"moves": [[9,9]]}')  # different stub; should NOT be called
    cache2 = PromptCache(path)
    planner2 = OllamaPlanner(5, 5, generate_fn=gen2, cache=cache2)
    plan = planner2.plan(make_obs((2, 2)), goal=(4, 2))
    assert calls2["n"] == 0                      # reused persisted response
    assert plan.candidates[0] == (3, 2)
