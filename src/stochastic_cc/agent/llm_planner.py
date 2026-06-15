"""LLM planner (the real, expensive, stochastic oracle).

``OllamaPlanner`` talks to a local Ollama server, but the HTTP call is injected
(``generate_fn``) so the prompt/parse logic is testable without a running model.

It returns a *ranked* list of candidate next-cells (best-first) so the agent's
semantic-repair policy works exactly as with the mock planner. Real latency and
token counts are recorded into the metrics stream (the measured `L` and cost).

A prompt cache keyed by (model, params, prompt) makes re-runs free and
deterministic; cache hits replay the original latency/tokens so cost accounting
stays honest regardless of caching.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from typing import Callable, Optional

from ..core.engine import Observation
from ..core.types import Coord
from .planner import PlanResult

_NEIGHBORS = (("N", (0, -1)), ("E", (1, 0)), ("S", (0, 1)), ("W", (-1, 0)))

GenerateFn = Callable[[str], dict]  # prompt -> {"response": str, "latency_s": float, "tokens": int}


class PromptCache:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.data: dict[str, dict] = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                self.data = json.load(fh)

    def get(self, key: str) -> Optional[dict]:
        return self.data.get(key)

    def put(self, key: str, value: dict) -> None:
        self.data[key] = value

    def save(self) -> None:
        if self.path:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh)


def make_ollama_generate(host: str, model: str, temperature: float, seed: int,
                         num_predict: int, timeout: float) -> GenerateFn:
    def _generate(prompt: str) -> dict:
        body = json.dumps({
            "model": model, "prompt": prompt, "stream": False,
            "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict},
        }).encode()
        req = urllib.request.Request(host + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            d = json.loads(resp.read())
        latency = time.time() - t0
        tokens = (d.get("eval_count") or 0) + (d.get("prompt_eval_count") or 0)
        return {"response": d.get("response", ""), "latency_s": latency, "tokens": tokens}
    return _generate


class OllamaPlanner:
    def __init__(self, width: int, height: int, walls=(), *,
                 model: str = "qwen2.5:7b-instruct", host: str = "http://localhost:11434",
                 temperature: float = 0.0, seed: int = 0, num_predict: int = 64,
                 timeout: float = 60.0, cache: Optional[PromptCache] = None,
                 generate_fn: Optional[GenerateFn] = None):
        self.width = width
        self.height = height
        self.walls = set(walls)
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.cache = cache
        self._generate = generate_fn or make_ollama_generate(
            host, model, temperature, seed, num_predict, timeout)

    # --- prompt / parse --------------------------------------------------
    def _neighbor_status(self, obs: Observation, coord: Coord) -> str:
        x, y = coord
        if not (0 <= x < self.width and 0 <= y < self.height):
            return "out-of-bounds"
        cell = obs.cells.get(coord)
        if cell is None:
            return "unknown"
        if cell.terrain == "wall":
            return "wall"
        if cell.occupant is not None and cell.occupant != obs.agent_id:
            return "occupied"
        return "empty"

    def _build_prompt(self, obs: Observation, goal: Coord) -> str:
        px, py = obs.position
        lines = []
        for name, (dx, dy) in _NEIGHBORS:
            nc = (px + dx, py + dy)
            lines.append(f"  {name} {list(nc)}: {self._neighbor_status(obs, nc)}")
        neighbor_block = "\n".join(lines)
        return (
            f"You control one agent on a {self.width}x{self.height} grid. "
            f"Coordinates are [x,y]; x is the column (0..{self.width-1}), "
            f"y is the row (0..{self.height-1}).\n"
            f"You are at {list(obs.position)}. Your goal is {list(goal)}.\n"
            f"Adjacent cells:\n{neighbor_block}\n\n"
            "Pick which adjacent cells to step into, preferring 'empty' cells that "
            "reduce the distance to the goal. Never choose wall, occupied, or "
            "out-of-bounds cells.\n"
            'Reply with ONLY JSON of the legal cells ranked best-first, e.g. '
            '{"moves": [[x,y],[x,y]]}.'
        )

    def _key(self, prompt: str) -> str:
        h = hashlib.sha256(f"{self.model}|{self.temperature}|{self.seed}|{prompt}".encode())
        return h.hexdigest()

    def _fallback(self, obs: Observation, goal: Coord) -> list[Coord]:
        px, py = obs.position
        free = [(px + dx, py + dy) for _, (dx, dy) in _NEIGHBORS
                if obs.is_free((px + dx, py + dy))]
        free.sort(key=lambda c: abs(c[0] - goal[0]) + abs(c[1] - goal[1]))
        return free

    def _parse(self, response: str, obs: Observation, goal: Coord) -> list[Coord]:
        try:
            start, end = response.index("{"), response.rindex("}")
            data = json.loads(response[start:end + 1])
            raw = data.get("moves", [])
        except (ValueError, json.JSONDecodeError):
            raw = []
        out: list[Coord] = []
        for m in raw:
            try:
                c = (int(m[0]), int(m[1]))
            except (TypeError, ValueError, IndexError):
                continue
            if c in out:
                continue
            if obs.is_free(c) and self._is_neighbor(obs.position, c):
                out.append(c)
        # Semantic repair needs alternatives: append any remaining legal neighbors
        # (code-level fallbacks, no extra oracle call) after the LLM's ranking.
        for c in self._fallback(obs, goal):
            if c not in out:
                out.append(c)
        return out

    @staticmethod
    def _is_neighbor(a: Coord, b: Coord) -> bool:
        return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1

    def plan(self, obs: Observation, goal: Coord) -> PlanResult:
        prompt = self._build_prompt(obs, goal)
        key = self._key(prompt)
        gen = self.cache.get(key) if self.cache else None
        if gen is None:
            gen = self._generate(prompt)
            if self.cache is not None:
                self.cache.put(key, gen)
        candidates = self._parse(gen["response"], obs, goal)
        return PlanResult(candidates=candidates,
                          latency_s=gen.get("latency_s", 0.0),
                          tokens=gen.get("tokens", 0))
