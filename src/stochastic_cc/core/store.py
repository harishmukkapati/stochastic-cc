"""Authoritative state with the Conditional Atomic Commit (CAC) primitive.

This is the heart of the system. *All* state changes go through
``conditional_atomic_commit``, which in one serializable transaction:

  1. validates the caller's read-set versions  (rejects stale reads => no TOCTOU),
  2. checks declarative preconditions          (rejects illegal actions),
  3. applies all mutations and bumps versions  (all-or-nothing).

No lock is ever held across an external (oracle) call: the caller perceives,
thinks for as long as it likes, then submits a commit that succeeds only if the
world it saw is still valid. Multi-cell actions (e.g. push) commit atomically in
a single transaction, so there is nothing to compensate or roll back.

Backend: SQLite with WAL + ``BEGIN IMMEDIATE`` serializes writers (giving
serializable semantics for the commit) while readers stay non-blocking. The same
interface maps directly onto Postgres ``SERIALIZABLE`` for the scaled system.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterable

from .types import (
    CELL_FIELDS,
    Cell,
    CommitResult,
    CommitStatus,
    Coord,
    Mutation,
    Precondition,
)


def _evaluate(op: str, value, expected) -> bool:
    if op == "is_none":
        return value is None
    if op == "not_none":
        return value is not None
    if op == "eq":
        return value == expected
    if op == "ne":
        return value != expected
    raise ValueError(f"unknown precondition op: {op!r}")


class SQLiteStore:
    """A versioned grid store. One connection per thread (thread-local)."""

    def __init__(self, path: str) -> None:
        self.path = str(path)
        self._local = threading.local()
        self._init_schema()

    # --- connection management -------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    def _init_schema(self) -> None:
        self._conn().execute(
            """
            CREATE TABLE IF NOT EXISTS cells (
                x INTEGER NOT NULL,
                y INTEGER NOT NULL,
                occupant TEXT,
                obj TEXT,
                terrain TEXT NOT NULL DEFAULT 'floor',
                version INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (x, y)
            )
            """
        )
        # index makes authoritative agent lookup O(1)-ish even at scale
        self._conn().execute("CREATE INDEX IF NOT EXISTS idx_occupant ON cells(occupant)")

    # --- admin / setup helpers (not the hot path) ------------------------
    def reset(self, width: int, height: int) -> None:
        """(Re)create an empty width x height grid, all versions at 0."""
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DELETE FROM cells")
            conn.executemany(
                "INSERT INTO cells (x, y, occupant, obj, terrain, version) "
                "VALUES (?, ?, NULL, NULL, 'floor', 0)",
                [(x, y) for x in range(width) for y in range(height)],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def set_cell(self, coord: Coord, *, occupant=..., obj=..., terrain=...) -> None:
        """Admin write for scenario setup. Does NOT bump version."""
        sets, params = [], []
        if occupant is not ...:
            sets.append("occupant=?"); params.append(occupant)
        if obj is not ...:
            sets.append("obj=?"); params.append(obj)
        if terrain is not ...:
            sets.append("terrain=?"); params.append(terrain)
        if not sets:
            return
        params.extend(coord)
        self._conn().execute(f"UPDATE cells SET {', '.join(sets)} WHERE x=? AND y=?", params)

    # --- reads ------------------------------------------------------------
    def get_cell(self, coord: Coord) -> Cell:
        row = self._conn().execute(
            "SELECT x, y, occupant, obj, terrain, version FROM cells WHERE x=? AND y=?", coord
        ).fetchone()
        if row is None:
            raise KeyError(f"no cell at {coord}")
        return _row_to_cell(row)

    def get_cells(self, coords: Iterable[Coord]) -> dict[Coord, Cell]:
        return {c: self.get_cell(c) for c in coords}

    def find_agent(self, agent_id: str) -> Coord | None:
        """Authoritative position of an agent (where it currently occupies a cell)."""
        row = self._conn().execute(
            "SELECT x, y FROM cells WHERE occupant=? LIMIT 1", (agent_id,)
        ).fetchone()
        return (row["x"], row["y"]) if row is not None else None

    def window(self, center: Coord, radius: int) -> dict[Coord, Cell]:
        cx, cy = center
        coords = [
            (x, y)
            for x in range(cx - radius, cx + radius + 1)
            for y in range(cy - radius, cy + radius + 1)
        ]
        out: dict[Coord, Cell] = {}
        for c in coords:
            try:
                out[c] = self.get_cell(c)
            except KeyError:
                continue  # off-grid
        return out

    # --- the one and only state mutator ----------------------------------
    def conditional_atomic_commit(
        self,
        read_set: dict[Coord, int],
        preconditions: list[Precondition],
        mutations: list[Mutation],
    ) -> CommitResult:
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")  # serialize writers => serializable commit
        try:
            # 1. validate read-set (catch concurrent changes => no TOCTOU)
            for coord, seen_version in read_set.items():
                row = conn.execute(
                    "SELECT version FROM cells WHERE x=? AND y=?", coord
                ).fetchone()
                if row is None or row["version"] != seen_version:
                    deltas = self._snapshot(conn, read_set.keys())
                    conn.execute("ROLLBACK")
                    return CommitResult(CommitStatus.CONFLICT, deltas=deltas,
                                        reason=f"stale read at {coord}")

            # 2. check preconditions
            for pc in preconditions:
                row = conn.execute(
                    "SELECT occupant, obj, terrain FROM cells WHERE x=? AND y=?", pc.coord
                ).fetchone()
                value = row[pc.field] if row is not None else None
                if not _evaluate(pc.op, value, pc.value):
                    coords = set(read_set) | {p.coord for p in preconditions}
                    deltas = self._snapshot(conn, coords)
                    conn.execute("ROLLBACK")
                    return CommitResult(CommitStatus.REJECTED, deltas=deltas,
                                        reason=f"precondition {pc.field} {pc.op} failed at {pc.coord}")

            # 3. apply all mutations atomically, bumping versions
            new_versions: dict[Coord, int] = {}
            for mu in mutations:
                bad = set(mu.set) - set(CELL_FIELDS)
                if bad:
                    conn.execute("ROLLBACK")
                    raise ValueError(f"illegal mutation fields: {bad}")
                assignments = ", ".join(f"{k}=?" for k in mu.set)
                params = list(mu.set.values()) + list(mu.coord)
                conn.execute(
                    f"UPDATE cells SET {assignments}, version=version+1 WHERE x=? AND y=?", params
                )
                v = conn.execute(
                    "SELECT version FROM cells WHERE x=? AND y=?", mu.coord
                ).fetchone()["version"]
                new_versions[mu.coord] = v

            conn.execute("COMMIT")
            return CommitResult(CommitStatus.COMMITTED, versions=new_versions)
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.OperationalError:
                pass
            raise

    def _snapshot(self, conn: sqlite3.Connection, coords) -> dict[Coord, Cell]:
        out: dict[Coord, Cell] = {}
        for c in coords:
            row = conn.execute(
                "SELECT x, y, occupant, obj, terrain, version FROM cells WHERE x=? AND y=?", c
            ).fetchone()
            if row is not None:
                out[c] = _row_to_cell(row)
        return out


def _row_to_cell(row: sqlite3.Row) -> Cell:
    return Cell(
        x=row["x"], y=row["y"], occupant=row["occupant"], obj=row["obj"],
        terrain=row["terrain"], version=row["version"],
    )


# --- action builders: turn an intent into (read_set, preconditions, mutations) ---

def build_move(agent: str, origin: Coord, target: Coord,
               versions: dict[Coord, int]) -> tuple[dict, list, list]:
    """Move ``agent`` from ``origin`` to an empty ``target`` (adjacency checked by caller)."""
    read_set = {origin: versions[origin], target: versions[target]}
    preconditions = [
        Precondition(origin, "occupant", "eq", agent),
        Precondition(target, "occupant", "is_none"),
        Precondition(target, "terrain", "ne", "wall"),
    ]
    mutations = [
        Mutation(origin, {"occupant": None}),
        Mutation(target, {"occupant": agent}),
    ]
    return read_set, preconditions, mutations


def build_push(agent: str, agent_cell: Coord, box_cell: Coord, dest: Coord,
               box_id: str, versions: dict[Coord, int]) -> tuple[dict, list, list]:
    """Agent pushes a box one cell: agent_cell -> box_cell, box -> dest. All-or-nothing."""
    read_set = {agent_cell: versions[agent_cell],
                box_cell: versions[box_cell],
                dest: versions[dest]}
    preconditions = [
        Precondition(agent_cell, "occupant", "eq", agent),
        Precondition(box_cell, "obj", "not_none"),
        Precondition(dest, "occupant", "is_none"),
        Precondition(dest, "obj", "is_none"),
        Precondition(dest, "terrain", "ne", "wall"),
    ]
    mutations = [
        Mutation(agent_cell, {"occupant": None}),
        Mutation(box_cell, {"occupant": agent, "obj": None}),
        Mutation(dest, {"obj": box_id}),
    ]
    return read_set, preconditions, mutations
