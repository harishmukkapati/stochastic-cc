"""Core value types for the authoritative state and the atomic commit primitive.

The commit is intentionally *declarative*: a caller submits the versions it read
(``read_set``), the conditions that must hold (``preconditions``), and the writes
to apply (``mutations``). No caller-supplied code runs inside the transaction, so
the primitive stays small, serializable, and verifiable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

Coord = tuple[int, int]

# Mutable fields a cell exposes. (`obj` avoids shadowing the builtin `object`.)
CELL_FIELDS = ("occupant", "obj", "terrain")


@dataclass(frozen=True)
class Cell:
    x: int
    y: int
    occupant: Optional[str]
    obj: Optional[str]
    terrain: str
    version: int

    @property
    def coord(self) -> Coord:
        return (self.x, self.y)


class CommitStatus(str, Enum):
    COMMITTED = "committed"   # read-set valid, preconditions held, writes applied
    CONFLICT = "conflict"     # a read-set version changed (stale read => TOCTOU avoided)
    REJECTED = "rejected"     # read-set valid but a precondition failed


@dataclass(frozen=True)
class Precondition:
    """A condition checked against current cell state inside the transaction."""

    coord: Coord
    field: str          # one of CELL_FIELDS
    op: str             # is_none | not_none | eq | ne
    value: Any = None


@dataclass(frozen=True)
class Mutation:
    """A set of field writes to apply atomically to one cell (bumps its version)."""

    coord: Coord
    set: dict[str, Any]


@dataclass
class CommitResult:
    status: CommitStatus
    versions: dict[Coord, int] = field(default_factory=dict)  # new versions on success
    deltas: dict[Coord, Cell] = field(default_factory=dict)   # current cells on conflict/reject
    reason: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status is CommitStatus.COMMITTED
