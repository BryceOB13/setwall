"""Projects, their sources, and the collections that subdivide them.

A **project** is the unit people actually think in — "the fairy-tale film", "Q3
brand refresh". It holds images from wherever they came from, so a board becomes
one *kind* of source rather than the top-level object. That is what lets sources
grow past Pinterest without a migration.

A **collection** is a declared role inside a project: characters, settings,
palette, props. Distinct from a universe, which is *discovered* by clustering —
collections are what the user (or an auto-suggestion they accepted) says a group
of images is *for*. Roles matter beyond organisation: they give a generation
request slots to fill, and slots are what make reference ordering meaningful
rather than arbitrary.

An image can belong to several collections. A costume reference is both wardrobe
and character; forcing a choice would lose information the model could use.

Tenancy
-------

Every project belongs to one account. ``projects.owner_id`` holds the account
id; NULL means the machine's owner (rows written before ownership existed),
exactly as ``boards.owner_id`` does. A :class:`ProjectStore` is bound to the
account it serves at construction and every read and write goes through that
scope: a token account sees and touches only its own rows, the owner sees
every account's rows. There is no unscoped store, so a caller cannot forget
the check.

**Slugs are unique per account, not globally.** Two accounts may both have a
project called "film". The uniqueness lives in one index,
``UNIQUE (COALESCE(owner_id, 'local-owner'), slug)``, rather than in a
tenant-prefixed slug, because the slug is what people see: it rides in tool
responses, in error messages and in the prompts an agent writes, and folding
an account id into it would leak the tenant into all of those and rewrite the
owner's existing slugs. The COALESCE makes the owner's legacy NULL rows and
the owner's new ``'local-owner'`` rows one namespace.

Collections carry no owner column. A collection hangs off its project through
a NOT NULL foreign key and is only ever reached through that project, so the
project's owner is the collection's owner; every method here that takes a
collection id first checks the id resolves inside the caller's scope.

The pre-tenancy table declared ``slug TEXT UNIQUE``, a constraint SQLite
cannot drop with ALTER, so :meth:`ProjectStore.init_schema` rebuilds an
old-shape table once (the documented create-copy-drop-rename recipe, foreign
keys off so the DROP cannot cascade into ``project_sources`` and
``collections``); ids are copied verbatim so the child rows keep pointing at
the right projects.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

from ..exceptions import SetwallError

if TYPE_CHECKING:
    import aiosqlite

logger = logging.getLogger(__name__)

# The owner's account id over stdio (identity._LOCAL_OWNER). Legacy rows with
# no owner_id belong to this account; the COALESCE in every scope clause and
# in the uniqueness index maps NULL onto it.
LOCAL_OWNER_ID = "local-owner"


class Tenant(Protocol):
    """What a store needs from an account: its id and whether it is the owner.

    ``identity.Account`` satisfies this; tests pass a ``SimpleNamespace``.
    """

    id: str

    @property
    def is_owner(self) -> bool: ...


class SourceType(StrEnum):
    """Where a project's images came from.

    This is also the dedup privacy boundary: anything public may share a global
    vector pool, anything the user supplied may not.
    """

    PINTEREST = "pinterest"
    URL = "url"
    UPLOAD = "upload"
    FOLDER = "folder"

    @property
    def is_public(self) -> bool:
        """Whether images from this source are already on the open internet."""
        return self in (SourceType.PINTEREST, SourceType.URL)


class Role(StrEnum):
    """What a collection of references is *for*.

    Roles double as generation slots: a shot request can ask for a character
    reference, a setting reference and a palette reference, and be filled from
    the matching collections in a defined order.
    """

    CHARACTER = "character"
    SETTING = "setting"
    PALETTE = "palette"
    PROP = "prop"
    LIGHTING = "lighting"
    WARDROBE = "wardrobe"
    TEXTURE = "texture"
    OTHER = "other"
    # A neighbourhood of the wall that a person named (see ``projects.worlds``).
    # Not a generation slot, and deliberately absent from ROLE_PROTOTYPES so the
    # zero-shot tagger can never propose one: a world exists only because someone
    # said so.
    WORLD = "world"


# Prototype phrases for zero-shot role suggestion. These get embedded once, in
# the same shared space as the images, and every image is scored against them —
# so auto-tagging costs one embedding call per role, ever, and no new model.
ROLE_PROTOTYPES: dict[Role, str] = {
    Role.CHARACTER: "a portrait of a person, their face, styling and presence",
    Role.SETTING: "an environment, location or interior space with no central figure",
    Role.PALETTE: "a study of colour and tone, colour swatches, a graded still",
    Role.PROP: "a single object, product or prop isolated as the subject",
    Role.LIGHTING: "a lighting study, the quality and direction of light in a scene",
    Role.WARDROBE: "clothing, costume, fabric and how a garment is worn",
    Role.TEXTURE: "surface texture, material detail, pattern filling the frame",
}

# The projects table's column DDL, shared by the CREATE and by the one-time
# rebuild so the two can never drift apart.
_PROJECTS_COLUMNS_SQL = """
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL,
    name TEXT NOT NULL,
    owner_id TEXT,
    created_at TEXT NOT NULL
"""

CREATE_PROJECT_TABLES_SQL = f"""
CREATE TABLE IF NOT EXISTS projects ({_PROJECTS_COLUMNS_SQL});

CREATE TABLE IF NOT EXISTS project_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    source_type TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    added_at TEXT NOT NULL,
    UNIQUE(project_id, source_type, source_ref)
);

CREATE TABLE IF NOT EXISTS collections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(project_id, name)
);

CREATE TABLE IF NOT EXISTS collection_images (
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    confidence REAL,
    assigned_by TEXT NOT NULL DEFAULT 'user',
    PRIMARY KEY (collection_id, content_hash)
);
"""

# Indexes ride separately because the projects table may be rebuilt between
# the CREATE and here; an index created on the old table dies with it.
CREATE_PROJECT_INDEXES_SQL = f"""
CREATE UNIQUE INDEX IF NOT EXISTS idx_projects_owner_slug
    ON projects(COALESCE(owner_id, '{LOCAL_OWNER_ID}'), slug);
CREATE INDEX IF NOT EXISTS idx_projects_owner ON projects(owner_id);
CREATE INDEX IF NOT EXISTS idx_project_sources_project ON project_sources(project_id);
CREATE INDEX IF NOT EXISTS idx_collections_project ON collections(project_id);
CREATE INDEX IF NOT EXISTS idx_collection_images_hash ON collection_images(content_hash);
"""

# Kept for callers that import the old single name.
CREATE_PROJECT_SQL = CREATE_PROJECT_TABLES_SQL + CREATE_PROJECT_INDEXES_SQL

_REBUILD_STAGING = "projects_tenancy_new"

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(name: str) -> str:
    """Stable, readable identifier for a project name.

    Raises:
        SetwallError: If the name has no usable characters.
    """
    slug = _SLUG_RE.sub("-", name.strip().lower()).strip("-")
    if not slug:
        raise SetwallError(f"Project name {name!r} produces an empty identifier")
    return slug


def _effective_owner(owner_id: str | None) -> str:
    """The account a row belongs to; NULL rows are the owner's."""
    return owner_id or LOCAL_OWNER_ID


@dataclass(frozen=True, slots=True)
class Project:
    """A body of visual work and everything feeding it."""

    id: int
    slug: str
    name: str
    created_at: str
    owner_id: str = LOCAL_OWNER_ID
    sources: tuple[tuple[SourceType, str], ...] = ()
    collections: tuple[Collection, ...] = ()

    def describe(self) -> dict[str, Any]:
        """Render for tool responses."""
        return {
            "project": self.slug,
            "name": self.name,
            "sources": [{"type": t.value, "ref": r} for t, r in self.sources],
            "collections": [c.describe() for c in self.collections],
        }


@dataclass(frozen=True, slots=True)
class Collection:
    """A named, role-tagged subset of a project's images."""

    id: int
    name: str
    role: Role
    size: int = 0
    hashes: tuple[str, ...] = field(default=())

    def describe(self) -> dict[str, Any]:
        """Render for tool responses."""
        return {"name": self.name, "role": self.role.value, "images": self.size}


class ProjectStore:
    """Reads and writes projects, sources and collections for one account.

    Bound to ``account`` at construction. A token account is confined to
    rows whose owner is its own id; the owner (``account.is_owner``) sees
    every account's rows and may address another account's project with the
    ``owner_id=`` keyword on :meth:`get`. New rows are always written under
    the bound account's id, owner included.
    """

    def __init__(self, db: aiosqlite.Connection, account: Tenant):
        self._db = db
        self._tenant_id: str = account.id
        self._sees_all: bool = bool(account.is_owner)

    @property
    def tenant_id(self) -> str:
        """The account id new rows are written under."""
        return self._tenant_id

    @property
    def sees_all(self) -> bool:
        """Whether this store reads across every account (the owner)."""
        return self._sees_all

    # ─── Schema ───

    async def init_schema(self) -> None:
        """Create the project tables, moving aside incompatible namesakes.

        A pre-tenancy ``projects`` table (no ``owner_id``, ``slug`` unique
        across every account) is rebuilt in place; see the module docstring.
        """
        from ..database import ensure_table_shape

        await ensure_table_shape(self._db, "projects", {"slug", "name", "created_at"})
        await ensure_table_shape(
            self._db, "collections", {"project_id", "name", "role", "created_at"}
        )
        await self._db.executescript(CREATE_PROJECT_TABLES_SQL)
        await self._upgrade_projects_ownership()
        await self._db.executescript(CREATE_PROJECT_INDEXES_SQL)
        await self._db.commit()

    async def _upgrade_projects_ownership(self) -> bool:
        """Rebuild a pre-tenancy ``projects`` table once. Idempotent.

        Returns True when a rebuild happened. The old table's ``slug TEXT
        UNIQUE`` cannot be dropped by ALTER, so the SQLite recipe applies:
        create the new table, copy every row with its id, drop the old table,
        rename the new one into place. Foreign keys are switched off for the
        duration so the DROP does not cascade-delete ``project_sources`` and
        ``collections``, and ``PRAGMA foreign_key_check`` runs before the
        commit so a broken child row aborts the whole thing.
        """
        cursor = await self._db.execute("PRAGMA table_info(projects)")
        columns = {row[1] for row in await cursor.fetchall()}
        if "owner_id" in columns:
            return False

        logger.info(
            "projects: rebuilding for per-account ownership (slug was unique across accounts)"
        )
        # PRAGMA foreign_keys is a no-op inside a transaction; make sure none is open.
        await self._db.commit()
        await self._db.execute("PRAGMA foreign_keys=OFF")
        try:
            await self._db.execute(f"DROP TABLE IF EXISTS {_REBUILD_STAGING}")
            await self._db.execute("BEGIN")
            await self._db.execute(
                f"CREATE TABLE {_REBUILD_STAGING} ({_PROJECTS_COLUMNS_SQL})"
            )
            await self._db.execute(
                f"INSERT INTO {_REBUILD_STAGING} (id, slug, name, owner_id, created_at) "
                f"SELECT id, slug, name, NULL, created_at FROM projects"
            )
            await self._db.execute("DROP TABLE projects")
            await self._db.execute(f"ALTER TABLE {_REBUILD_STAGING} RENAME TO projects")
            cursor = await self._db.execute("PRAGMA foreign_key_check")
            broken = list(await cursor.fetchall())
            if broken:
                raise SetwallError(
                    f"projects rebuild would orphan {len(broken)} child row(s); aborted"
                )
            await self._db.commit()
        except BaseException:
            await self._db.rollback()
            raise
        finally:
            await self._db.execute("PRAGMA foreign_keys=ON")
        return True

    # ─── Scope ───

    def _scope(self, alias: str = "") -> tuple[str, tuple[str, ...]]:
        """SQL predicate confining ``projects`` rows to this store's account.

        ``alias`` is the table alias prefix in the surrounding query (``"p."``).
        """
        if self._sees_all:
            return "1", ()
        return f"COALESCE({alias}owner_id, '{LOCAL_OWNER_ID}') = ?", (self._tenant_id,)

    async def _guard_collections(self, collection_ids: list[int]) -> None:
        """Refuse collection ids that do not sit in a project this store may see.

        Raises:
            SetwallError: On the first id outside the account's projects.
        """
        if self._sees_all or not collection_ids:
            return
        scope_sql, scope_params = self._scope("p.")
        placeholders = ",".join("?" for _ in collection_ids)
        cursor = await self._db.execute(
            f"SELECT c.id FROM collections c JOIN projects p ON p.id = c.project_id "
            f"WHERE c.id IN ({placeholders}) AND {scope_sql}",
            (*collection_ids, *scope_params),
        )
        visible = {row[0] for row in await cursor.fetchall()}
        for cid in collection_ids:
            if cid not in visible:
                raise SetwallError(
                    f"Collection {cid} is not in a project on this account."
                )

    # ─── Projects ───

    async def create(self, name: str) -> Project:
        """Create a project for this account, or return its existing one.

        Idempotent per account: the same name twice is one project, and the
        same name on two accounts is two projects that never meet.
        """
        slug = slugify(name)
        now = datetime.now(UTC).isoformat()
        await self._db.execute(
            "INSERT INTO projects (slug, name, owner_id, created_at) VALUES (?, ?, ?, ?) "
            f"ON CONFLICT(COALESCE(owner_id, '{LOCAL_OWNER_ID}'), slug) DO NOTHING",
            (slug, name, self._tenant_id, now),
        )
        await self._db.commit()
        logger.info("Project ready: %s (%s)", slug, self._tenant_id)
        return await self.get(slug, owner_id=self._tenant_id)

    async def get(self, slug: str, *, owner_id: str | None = None) -> Project:
        """Load a project with its sources and collections.

        A token account resolves ``slug`` among its own projects; passing a
        foreign ``owner_id`` finds nothing. The owner resolves it among every
        account's projects, preferring the owner's own; when the slug exists
        on several other accounts and ``owner_id`` was not given, the call
        refuses rather than pick one, because a rename or an attach on the
        wrong tenant's project would be silent.

        Raises:
            SetwallError: If no visible project has that slug, or the owner's
                lookup is ambiguous.
        """
        rows = await self._candidate_rows(slug, owner_id)
        if not rows:
            known = await self.list_slugs()
            raise SetwallError(
                f"No project {slug!r}. Known projects: {', '.join(known) or 'none yet'}"
            )
        row = rows[0]
        if len(rows) > 1 and _effective_owner(row[3]) != self._tenant_id:
            owners = ", ".join(_effective_owner(r[3]) for r in rows)
            raise SetwallError(
                f"Project {slug!r} exists on {len(rows)} accounts ({owners}); "
                f"pass owner_id= to pick one."
            )
        project_id = row[0]

        cur = await self._db.execute(
            "SELECT source_type, source_ref FROM project_sources WHERE project_id = ? "
            "ORDER BY added_at",
            (project_id,),
        )
        sources = tuple((SourceType(t), r) for t, r in await cur.fetchall())

        return Project(
            id=project_id,
            slug=row[1],
            name=row[2],
            created_at=row[4],
            owner_id=_effective_owner(row[3]),
            sources=sources,
            collections=tuple(await self.collections(project_id)),
        )

    async def _candidate_rows(self, slug: str, owner_id: str | None) -> list[Any]:
        """Visible ``projects`` rows for a slug, this account's own first."""
        if not self._sees_all:
            if owner_id is not None and owner_id != self._tenant_id:
                return []
            owner_id = self._tenant_id
        clauses = ["slug = ?"]
        params: list[Any] = [slug]
        if owner_id is not None:
            clauses.append(f"COALESCE(owner_id, '{LOCAL_OWNER_ID}') = ?")
            params.append(owner_id)
        cur = await self._db.execute(
            f"SELECT id, slug, name, owner_id, created_at FROM projects "
            f"WHERE {' AND '.join(clauses)} "
            f"ORDER BY (COALESCE(owner_id, '{LOCAL_OWNER_ID}') = ?) DESC, created_at",
            (*params, self._tenant_id),
        )
        return list(await cur.fetchall())

    async def list_slugs(self) -> list[str]:
        """Every visible project slug, oldest first.

        For the owner a slug shared by several accounts appears once.
        """
        scope_sql, scope_params = self._scope()
        cur = await self._db.execute(
            f"SELECT slug FROM projects WHERE {scope_sql} "
            f"GROUP BY slug ORDER BY MIN(created_at)",
            scope_params,
        )
        return [r[0] for r in await cur.fetchall()]

    async def list_projects(self) -> list[tuple[str, str]]:
        """Every visible ``(slug, owner_id)`` pair, oldest first."""
        scope_sql, scope_params = self._scope()
        cur = await self._db.execute(
            f"SELECT slug, owner_id FROM projects WHERE {scope_sql} ORDER BY created_at",
            scope_params,
        )
        return [(r[0], _effective_owner(r[1])) for r in await cur.fetchall()]

    async def add_source(
        self, slug: str, source_type: SourceType, source_ref: str
    ) -> Project:
        """Attach a board, folder or upload to a project."""
        project = await self.get(slug)
        await self._db.execute(
            "INSERT INTO project_sources (project_id, source_type, source_ref, added_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
            (project.id, source_type.value, source_ref, datetime.now(UTC).isoformat()),
        )
        await self._db.commit()
        logger.info("Attached %s source to %s: %s", source_type.value, slug, source_ref)
        return await self.get(slug, owner_id=project.owner_id)

    # ─── Collections ───

    async def collections(self, project_id: int) -> list[Collection]:
        """Every collection in a visible project, with membership counts."""
        scope_sql, scope_params = self._scope("p.")
        cur = await self._db.execute(
            f"""
            SELECT c.id, c.name, c.role, COUNT(ci.content_hash)
            FROM collections c
            JOIN projects p ON p.id = c.project_id
            LEFT JOIN collection_images ci ON ci.collection_id = c.id
            WHERE c.project_id = ? AND {scope_sql}
            GROUP BY c.id ORDER BY c.created_at
            """,
            (project_id, *scope_params),
        )
        return [
            Collection(id=r[0], name=r[1], role=Role(r[2]), size=r[3])
            for r in await cur.fetchall()
        ]

    async def create_collection(self, slug: str, name: str, role: Role) -> Collection:
        """Declare a role-tagged collection inside a project."""
        project = await self.get(slug)
        await self._db.execute(
            "INSERT INTO collections (project_id, name, role, created_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(project_id, name) DO UPDATE SET role = excluded.role",
            (project.id, name, role.value, datetime.now(UTC).isoformat()),
        )
        await self._db.commit()
        for c in await self.collections(project.id):
            if c.name == name:
                return c
        raise SetwallError(f"Collection {name!r} vanished after creation")

    async def assign(
        self,
        collection_id: int,
        hashes: list[str],
        *,
        assigned_by: str = "user",
        confidences: list[float] | None = None,
    ) -> int:
        """Put images into a collection. Re-assigning is idempotent."""
        if not hashes:
            return 0
        await self._guard_collections([collection_id])
        rows = [
            (
                collection_id,
                h,
                (confidences[i] if confidences and i < len(confidences) else None),
                assigned_by,
            )
            for i, h in enumerate(hashes)
        ]
        await self._db.executemany(
            "INSERT INTO collection_images (collection_id, content_hash, confidence, assigned_by) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(collection_id, content_hash) DO UPDATE SET "
            "confidence = excluded.confidence, assigned_by = excluded.assigned_by",
            rows,
        )
        await self._db.commit()
        return len(rows)

    async def hashes_in(self, collection_id: int) -> list[str]:
        """Content hashes belonging to one collection."""
        await self._guard_collections([collection_id])
        cur = await self._db.execute(
            "SELECT content_hash FROM collection_images WHERE collection_id = ?",
            (collection_id,),
        )
        return [r[0] for r in await cur.fetchall()]

    async def collection_by_name(self, slug: str, name: str) -> Collection | None:
        """One collection of a project by exact name, or None if it has none.

        Raises:
            SetwallError: If no visible project has that slug.
        """
        project = await self.get(slug)
        for c in project.collections:
            if c.name == name:
                return c
        return None

    async def rename_collection(self, collection_id: int, new_name: str) -> None:
        """Rename a collection; the (project, name) pair stays unique.

        Raises:
            SetwallError: If the project already has a collection called
                ``new_name``. Renaming onto a live name would silently merge two
                things the user kept apart, so it is refused rather than resolved.
        """
        await self._guard_collections([collection_id])
        try:
            await self._db.execute(
                "UPDATE collections SET name = ? WHERE id = ?", (new_name, collection_id)
            )
        except sqlite3.IntegrityError as exc:
            raise SetwallError(
                f"This project already has a collection named {new_name!r}"
            ) from exc
        await self._db.commit()

    async def unassign(self, collection_id: int, hashes: list[str]) -> int:
        """Take images out of a collection. Hashes it never held are ignored.

        Returns:
            Number of memberships actually removed.
        """
        if not hashes:
            return 0
        await self._guard_collections([collection_id])
        placeholders = ",".join("?" for _ in hashes)
        cur = await self._db.execute(
            f"DELETE FROM collection_images WHERE collection_id = ? "
            f"AND content_hash IN ({placeholders})",
            (collection_id, *hashes),
        )
        await self._db.commit()
        return int(cur.rowcount)

    async def hashes_in_any(self, collection_ids: list[int]) -> list[str]:
        """Distinct content hashes across several collections, hash-ascending.

        Sorted so the union is canonical: the same memberships always yield
        the same list, whatever order the collections or rows were written in.
        """
        if not collection_ids:
            return []
        await self._guard_collections(collection_ids)
        placeholders = ",".join("?" for _ in collection_ids)
        cur = await self._db.execute(
            f"SELECT DISTINCT content_hash FROM collection_images "
            f"WHERE collection_id IN ({placeholders}) ORDER BY content_hash",
            tuple(collection_ids),
        )
        return [r[0] for r in await cur.fetchall()]

    async def projects_with_source(self, source_ref: str) -> list[str]:
        """Slugs of every visible project that lists ``source_ref`` as a source.

        Oldest first. Lets a tool that only knows a board URL find the project
        whose worlds apply to it; the caller decides what to do when there are
        several.
        """
        scope_sql, scope_params = self._scope("p.")
        cur = await self._db.execute(
            f"""
            SELECT p.slug FROM projects p
            JOIN project_sources ps ON ps.project_id = p.id
            WHERE ps.source_ref = ? AND {scope_sql}
            ORDER BY p.created_at
            """,
            (source_ref, *scope_params),
        )
        return [r[0] for r in await cur.fetchall()]

    async def project_hashes(self, slug: str) -> list[str]:
        """Every image content hash reachable from a project's sources.

        Joins through the pins table for board sources; other source types are
        added as their ingestion paths land.
        """
        project = await self.get(slug)
        board_refs = [r for t, r in project.sources if t is SourceType.PINTEREST]
        if not board_refs:
            return []
        placeholders = ",".join("?" for _ in board_refs)
        cur = await self._db.execute(
            f"""
            SELECT DISTINCT p.content_hash FROM pins p
            JOIN boards b ON p.board_id = b.id
            WHERE b.url IN ({placeholders}) AND p.content_hash IS NOT NULL
            """,
            tuple(board_refs),
        )
        return [r[0] for r in await cur.fetchall()]
