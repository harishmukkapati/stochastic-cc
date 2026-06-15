"""Closed-form cost model for coordination policies over an expensive stochastic oracle.

The "transaction body" is an LLM plan invocation. Unlike classical concurrency
control, aborting is NOT free: every replan pays the oracle again (latency `L`
seconds + `tokens_per_plan` tokens). We express each policy's expected cost per
completed task as a function of contention intensity `rho`.

Contention model
----------------
`rho` is the expected number of conflicting peer-commits that land in an agent's
Time-of-Check-to-Time-of-Use window. The per-attempt commit-success probability
is `p = exp(-rho)` (probability that zero conflicting commits arrive in the
window, Poisson). `rho` grows with the number of agents, with the oracle latency
`L` (a slower oracle = a wider TOCTOU window), and shrinks with the number of
resources. So a slower/more expensive oracle mechanically causes more aborts --
the heart of the inverted-abort-cost regime.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    """Parameters of the cost model. Defaults model a mid-sized hosted LLM."""

    L: float = 2.0                 # oracle (plan) latency, seconds
    tokens_per_plan: int = 1500    # tokens billed per oracle invocation
    price_per_token: float = 2e-6  # $/token (~$2 per 1M tokens)
    q: float = 0.6                 # code-level repair success probability
    eps: float = 0.05              # repair latency, seconds (cheap)
    reserve_overhead: float = 0.5  # fixed coordination latency for pessimistic reserve, seconds
    alpha: float = 1e-3            # $ value of one second of latency
    queue_model: str = "mm1"       # "mm1" (realistic) or "linear" (the old, too-generous model)

    @property
    def dollars_per_oracle_call(self) -> float:
        return self.tokens_per_plan * self.price_per_token


POLICIES = ("optimistic_replan", "optimistic_repair", "pessimistic_reserve", "cost_aware")


def _oracle_calls(cfg: Config, p: np.ndarray) -> dict[str, np.ndarray]:
    """Expected oracle (LLM) invocations per completed task."""
    fails = (1.0 - p) / p  # expected number of failed attempts before first success
    return {
        "optimistic_replan": 1.0 / p,                       # every attempt re-invokes the oracle
        "optimistic_repair": 1.0 + (1.0 - cfg.q) * fails,   # only non-repairable failures re-invoke
        "pessimistic_reserve": np.ones_like(p),             # reserve first => never plan a doomed action
    }


def _reserve_wait(cfg: Config, p: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Queueing delay an agent suffers waiting for a contended reservation.

    A reserved resource behaves like a server: while one agent holds it (and
    plans), peers that want it must wait. We treat utilization as the
    probability the target is contended, ``u = 1 - p``, and use the standard
    M/M/1 queue wait ``W_q = u/(1-u) * service_time`` with service time ~ L.

    This is the key correction over the earlier *linear* term: real queueing is
    superlinear and blows up as the resource saturates, so pessimistic
    reservation is *not* cheap at high contention.
    """
    if cfg.queue_model == "linear":
        return rho * cfg.L
    u = np.clip(1.0 - p, 0.0, 0.985)  # clip avoids a literal infinity at saturation
    return (u / (1.0 - u)) * cfg.L


def _latency(cfg: Config, p: np.ndarray, rho: np.ndarray) -> dict[str, np.ndarray]:
    """Expected wall-clock latency per completed task, seconds."""
    fails = (1.0 - p) / p
    return {
        "optimistic_replan": cfg.L / p,                                       # each retry replans (cost L)
        "optimistic_repair": cfg.L + fails * (cfg.q * cfg.eps + (1.0 - cfg.q) * cfg.L),
        # pessimistic pays a fixed reserve round-trip always, plus realistic queueing
        "pessimistic_reserve": cfg.reserve_overhead + cfg.L + _reserve_wait(cfg, p, rho),
    }


def costs(cfg: Config, rho: np.ndarray) -> dict[str, np.ndarray]:
    """Combined cost per completed task = dollars(oracle) + alpha * latency.

    Returns a dict keyed by policy name (including the derived ``cost_aware``
    lower envelope), each an array aligned with ``rho``.
    """
    rho = np.asarray(rho, dtype=float)
    p = np.exp(-rho)
    cdollar = cfg.dollars_per_oracle_call

    oracle = _oracle_calls(cfg, p)
    lat = _latency(cfg, p, rho)

    out: dict[str, np.ndarray] = {}
    for name in ("optimistic_replan", "optimistic_repair", "pessimistic_reserve"):
        out[name] = cdollar * oracle[name] + cfg.alpha * lat[name]

    # The cost-aware policy is, by construction, the per-contention minimum of the
    # realistic candidates (repair-capable optimism vs. pessimistic reservation).
    out["cost_aware"] = np.minimum(out["optimistic_repair"], out["pessimistic_reserve"])
    return out


def breakdown(cfg: Config, rho: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Return oracle-calls, latency, dollars and combined cost for each policy."""
    rho = np.asarray(rho, dtype=float)
    p = np.exp(-rho)
    cdollar = cfg.dollars_per_oracle_call
    oracle = _oracle_calls(cfg, p)
    lat = _latency(cfg, p, rho)
    combined = costs(cfg, rho)

    result: dict[str, dict[str, np.ndarray]] = {}
    for name in ("optimistic_replan", "optimistic_repair", "pessimistic_reserve"):
        result[name] = {
            "oracle_calls": oracle[name],
            "latency": lat[name],
            "dollars": cdollar * oracle[name],
            "combined": combined[name],
        }
    return result


def find_crossover(
    cfg: Config,
    rho_min: float = 1e-3,
    rho_max: float = 3.0,
    n: int = 4000,
) -> float | None:
    """Contention `rho*` where pessimistic first becomes cheaper than optimistic-repair.

    Returns ``None`` if no crossover exists in the range (i.e. one policy
    dominates everywhere -> the result would be "obvious" and not paper-worthy).
    """
    rho = np.linspace(rho_min, rho_max, n)
    c = costs(cfg, rho)
    diff = c["pessimistic_reserve"] - c["optimistic_repair"]  # >0: optimistic better; <0: pessimistic better
    # We require optimism to win at the low end and pessimism to win at the high end.
    if diff[0] <= 0 or diff[-1] >= 0:
        return None
    idx = int(np.argmax(diff < 0))  # first index where pessimistic overtakes
    # linear interpolation for a smoother crossover estimate
    x0, x1 = rho[idx - 1], rho[idx]
    y0, y1 = diff[idx - 1], diff[idx]
    return float(x0 - y0 * (x1 - x0) / (y1 - y0))


def winning_regions(
    cfg: Config,
    rho_min: float = 1e-3,
    rho_max: float = 3.0,
    n: int = 4000,
    candidates: tuple[str, ...] = ("optimistic_repair", "pessimistic_reserve"),
) -> list[tuple[float, float, str]]:
    """Segment the contention axis by which fixed policy is cheapest.

    With realistic (M/M/1) queueing the pessimistic policy can win only in a
    *middle* band (optimism wins when nearly empty, and again when so saturated
    that reservation queueing explodes). Returns ``[(rho_start, rho_end, policy)]``.
    More than one region => no single fixed policy is best => adaptivity has value.
    """
    rho = np.linspace(rho_min, rho_max, n)
    c = costs(cfg, rho)
    stack = np.vstack([c[k] for k in candidates])
    win = np.argmin(stack, axis=0)

    regions: list[tuple[float, float, str]] = []
    start = 0
    for i in range(1, len(rho)):
        if win[i] != win[start]:
            regions.append((float(rho[start]), float(rho[i - 1]), candidates[win[start]]))
            start = i
    regions.append((float(rho[start]), float(rho[-1]), candidates[win[start]]))
    return regions


def adaptive_summary(cfg: Config, rho_min: float = 1e-3, rho_max: float = 3.0, n: int = 4000) -> dict:
    """Quantify how much an adaptive (cost-aware) policy beats the best *fixed* one."""
    rho = np.linspace(rho_min, rho_max, n)
    c = costs(cfg, rho)
    best_fixed_mean = min(float(np.mean(c["optimistic_repair"])),
                          float(np.mean(c["pessimistic_reserve"])))
    aware_mean = float(np.mean(c["cost_aware"]))
    return {
        "regions": winning_regions(cfg, rho_min, rho_max, n),
        "adaptive_gain_pct": 100.0 * (best_fixed_mean - aware_mean) / best_fixed_mean,
        "regret_fix_optimistic": float(np.max(c["optimistic_repair"] - c["cost_aware"])),
        "regret_fix_pessimistic": float(np.max(c["pessimistic_reserve"] - c["cost_aware"])),
    }
