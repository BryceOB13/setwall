"""Locked blocks — the user-state half of the knowledge schema.

A locked block is the thing the corpus says must never be paraphrased: a
character phrase, a wardrobe list, a location description, a palette/light
clause, a style clause, a guard tail. The recasting lesson (~348 credits) and
the corpus's hardest rule ("paraphrase is drift") set the design:

* **Verbatim**: content is stored and returned byte-identical, and every read
  re-verifies a SHA-256 recorded at write time — an out-of-band edit to the
  database surfaces as an error, never as silent drift into a render.
* **Immutable versions**: rows are never updated. A change INSERTs version
  n+1; history stays legible and any shot can name the version it used.
* **Tenant-scoped**: owner_id follows the boards.owner_id convention, except
  stored as '' (not NULL) for the machine owner so the UNIQUE constraint
  actually bites — SQLite treats NULLs as distinct in unique indexes.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from enum import StrEnum

import aiosqlite

OWNER_LOCAL = ""  # machine owner sentinel; see module docstring

# The lineage convention for derived_from entries: "kind:identifier".
# Declared here so both halves of the future lineage graph import ONE
# definition instead of re-inventing the string format.
LINEAGE_KINDS = frozenset({"pin", "asset", "board", "generation", "url"})


def lineage_ref(kind: str, identifier: str | int) -> str:
    """Build a derived_from entry, e.g. lineage_ref("pin", 41) -> "pin:41"."""
    if kind not in LINEAGE_KINDS:
        raise ValueError(f"unknown lineage kind {kind!r}; allowed: {sorted(LINEAGE_KINDS)}")
    return f"{kind}:{identifier}"


def _validate_lineage(entries: tuple[str, ...]) -> None:
    for entry in entries:
        kind, sep, rest = entry.partition(":")
        if not sep or not rest or kind not in LINEAGE_KINDS:
            raise ValueError(
                f"derived_from entry {entry!r} is not 'kind:identifier' with "
                f"kind in {sorted(LINEAGE_KINDS)} — use lineage_ref()"
            )


class BlockType(StrEnum):
    CHARACTER = "character"
    WARDROBE = "wardrobe"
    LOCATION = "location"
    PALETTE_LIGHT = "palette_light"
    STYLE = "style"
    GUARD = "guard"


class BlockIntegrityError(RuntimeError):
    """Stored content no longer matches its recorded hash."""


def _sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LockedBlock:
    id: int
    owner_id: str
    project: str
    block_type: BlockType
    name: str
    version: int
    content: str
    content_sha256: str
    derived_from: tuple[str, ...]
    recipe_key: str | None
    notes: str | None
    created_at: str


def _row_to_block(row: aiosqlite.Row) -> LockedBlock:
    content = row["content"]
    recorded = row["content_sha256"]
    actual = _sha256(content)
    if actual != recorded:
        raise BlockIntegrityError(
            f"locked block {row['project']}/{row['block_type']}/{row['name']} "
            f"v{row['version']}: content hash {actual[:12]} does not match the "
            f"recorded {recorded[:12]} — the stored text was modified outside "
            f"the store. Refusing to inject drifted content."
        )
    return LockedBlock(
        id=row["id"],
        owner_id=row["owner_id"],
        project=row["project"],
        block_type=BlockType(row["block_type"]),
        name=row["name"],
        version=row["version"],
        content=content,
        content_sha256=recorded,
        derived_from=tuple(json.loads(row["derived_from_json"])),
        recipe_key=row["recipe_key"],
        notes=row["notes"],
        created_at=row["created_at"],
    )


class BlockStore:
    """Versioned, hash-verified storage for a project's locked blocks."""

    def __init__(self, db: aiosqlite.Connection):
        self._db = db
        self._db.row_factory = aiosqlite.Row

    async def lock(
        self,
        *,
        project: str,
        block_type: BlockType,
        name: str,
        content: str,
        owner_id: str = OWNER_LOCAL,
        derived_from: tuple[str, ...] = (),
        recipe_key: str | None = None,
        notes: str | None = None,
    ) -> LockedBlock:
        """Insert the next version of a block. Never updates an existing row.

        Version assignment is a single atomic INSERT..SELECT — a read-then-
        insert here loses a race between two concurrent lock() calls and
        surfaces as a raw UNIQUE violation. The retry loop covers the
        remaining cross-connection window (two processes on one file), where
        the UNIQUE constraint still prevents corruption but the loser needs
        another attempt rather than an opaque crash.
        """
        if not content.strip():
            raise ValueError("a locked block cannot be empty")
        if not project.strip() or not name.strip():
            raise ValueError("project and name are required")
        _validate_lineage(derived_from)
        sha = _sha256(content)

        last_error: sqlite3.IntegrityError | None = None
        for _ in range(5):
            try:
                cursor = await self._db.execute(
                    """
                    INSERT INTO locked_blocks
                        (owner_id, project, block_type, name, version, content,
                         content_sha256, derived_from_json, recipe_key, notes)
                    SELECT ?, ?, ?, ?, COALESCE(MAX(version), 0) + 1,
                           ?, ?, ?, ?, ?
                    FROM locked_blocks
                    WHERE owner_id = ? AND project = ? AND block_type = ?
                      AND name = ?
                    """,
                    (
                        owner_id,
                        project,
                        block_type.value,
                        name,
                        content,
                        sha,
                        json.dumps(list(derived_from)),
                        recipe_key,
                        notes,
                        owner_id,
                        project,
                        block_type.value,
                        name,
                    ),
                )
                await self._db.commit()
                got = await self._db.execute(
                    "SELECT * FROM locked_blocks WHERE id = ?", (cursor.lastrowid,)
                )
                row = await got.fetchone()
                if row is None:  # pragma: no cover - the insert just succeeded
                    raise BlockIntegrityError("The block vanished between insert and read.")
                return _row_to_block(row)
            except sqlite3.IntegrityError as exc:
                last_error = exc
                await self._db.rollback()
        raise RuntimeError(
            f"could not lock block {project}/{block_type.value}/{name}: version "
            "contention persisted across retries"
        ) from last_error

    async def latest(
        self,
        *,
        project: str,
        block_type: BlockType,
        name: str,
        owner_id: str = OWNER_LOCAL,
    ) -> LockedBlock | None:
        cursor = await self._db.execute(
            """
            SELECT * FROM locked_blocks
            WHERE owner_id = ? AND project = ? AND block_type = ? AND name = ?
            ORDER BY version DESC LIMIT 1
            """,
            (owner_id, project, block_type.value, name),
        )
        row = await cursor.fetchone()
        return _row_to_block(row) if row else None

    async def bible(
        self, *, project: str, owner_id: str = OWNER_LOCAL
    ) -> list[LockedBlock]:
        """The latest version of every block in the project, bible-ordered.

        Order matches the corpus's shot-prompt assembly order: character,
        wardrobe, location, palette/light, style, guards.
        """
        cursor = await self._db.execute(
            """
            SELECT lb.* FROM locked_blocks lb
            JOIN (
                SELECT block_type, name, MAX(version) AS v FROM locked_blocks
                WHERE owner_id = ? AND project = ?
                GROUP BY block_type, name
            ) latest ON lb.block_type = latest.block_type
                    AND lb.name = latest.name AND lb.version = latest.v
            WHERE lb.owner_id = ? AND lb.project = ?
            """,
            (owner_id, project, owner_id, project),
        )
        rows = await cursor.fetchall()
        order = {t.value: i for i, t in enumerate(BlockType)}
        blocks = [_row_to_block(r) for r in rows]
        blocks.sort(key=lambda b: (order[b.block_type.value], b.name))
        return blocks

    async def history(
        self,
        *,
        project: str,
        block_type: BlockType,
        name: str,
        owner_id: str = OWNER_LOCAL,
    ) -> list[LockedBlock]:
        cursor = await self._db.execute(
            """
            SELECT * FROM locked_blocks
            WHERE owner_id = ? AND project = ? AND block_type = ? AND name = ?
            ORDER BY version ASC
            """,
            (owner_id, project, block_type.value, name),
        )
        return [_row_to_block(r) for r in await cursor.fetchall()]
