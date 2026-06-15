"""Core infrastructure: authoritative state, the atomic commit primitive, metrics.

This is the verified substrate of the system (Option-A design): a versioned
source of truth mutated only through a single Conditional Atomic Commit (CAC),
plus the event/metrics schema that lets us measure the decisive variable `q`
(repair feasibility).
"""
