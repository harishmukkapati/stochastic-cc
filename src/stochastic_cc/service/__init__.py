"""Stateless coordination service (Tier 2).

Exposes perception (`/state`) and action (`/action/*`) over the authoritative
store's atomic commit. Holds no business state of its own, so it scales
horizontally -- all correctness lives in the store's serializable commit.
"""
