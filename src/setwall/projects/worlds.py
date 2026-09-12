"""Worlds: neighbourhoods of the wall that a person has named.

Why this is not the refuted feature. docs/DECISIONS.md records a settled
decision, **No clustering into universes**: cosine k-means silhouette over the four real
boards measured 0.162 / 0.182 / 0.264 / 0.227 (k=2..8), three of four below the
0.25 "no substantial structure" line, and the finding replicated twice. The
partition is not in the geometry. So nothing in this module discovers a
partition, files an image into one, or promises an ID that survives a
re-index. Anyone who reaches for "auto-file the wall into worlds" is reaching
for the thing that was measured absent.

What a world is instead: a collection (``Role.WORLD``) whose membership a
person declared. Supervised end to end —

- **The wall suggests.** :func:`suggest_worlds` wraps the moodboard's fixed
  medoid pattern — ``deterministic_groups``: hash-canonical order, most-central
  seed, farthest-point medoids, zero randomness — and returns *unnamed*
  neighbourhoods. A :class:`WorldSuggestion` has no name field at all, so it
  cannot be mistaken for a world, and nothing here writes it anywhere.
- **The person names and confirms.** :func:`create_world` is the only way a
  world comes into being, and it takes both the name and the hashes from the
  caller. A suggestion becomes a world only when someone hands its hashes back
  with a name — possibly pruned, possibly merged with another, possibly not at
  all.
- **Membership is explicit.** Stored as rows, edited by :func:`add_to_world`
  and :func:`remove_from_world`, never inferred. An image may sit in several
  worlds: the store already says a costume reference is both wardrobe and
  character, and a lantern-lit alley is both "night market" and "the chase".

Worlds steer selection by narrowing the candidate pool *before* ranking.
:func:`scope_hashes` returns the union of the named worlds intersected with the
wall the caller already loaded; it only ever narrows. The wall itself is read
through ``pipeline._board_hashes`` — the single tenancy chokepoint — and this
module never reads pins, so a world filter cannot widen what an account is
allowed to see.

Tenancy rides on the store. Every function here takes a :class:`ProjectStore`,
and a store is bound to one account at construction: a token account's store
resolves ``project`` among that account's projects only, so another account's
world is "no such project" rather than a filter, a rename target or an attach
point; the owner's store sees every account. Nothing in this module reads the
projects tables directly, so there is no second path around that scope.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..exceptions import SetwallError
from ..selection.moodboard import deterministic_groups
from .store import Collection, ProjectStore, Role

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WorldSuggestion:
    """An unnamed neighbourhood the wall proposes. Not a world.

    Deliberately has no ``name``: a name is the one thing only a person can
    supply, and giving this class a slot for one is how a suggestion gets
    mistaken for a decision.
    """

    medoid_hash: str
    hashes: tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.hashes)

    def describe(self) -> dict[str, Any]:
        """Render for tool responses; ``name`` is None until a person fills it."""
        return {
            "name": None,
            "medoid": self.medoid_hash,
            "images": self.size,
            "hashes": list(self.hashes),
            "provenance": (
                "deterministic medoid neighbourhood, no RNG, no LLM — a proposal. "
                "It becomes a world only if you name it: "
                "create_world(project, name, hashes)."
            ),
        }


@dataclass(frozen=True, slots=True)
class World:
    """A user-named, explicitly-membered subset of a project's wall."""

    id: int
    name: str
    hashes: tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.hashes)

    def describe(self) -> dict[str, Any]:
        """Render for tool responses."""
        return {"name": self.name, "images": self.size, "hashes": list(self.hashes)}


def suggest_worlds(
    matrix: np.ndarray, hashes: list[str], k: int
) -> list[WorldSuggestion]:
    """Propose ``k`` unnamed neighbourhoods of the wall. Deterministic, offline.

    Same images and embeddings produce byte-identical suggestions on every
    run, in every process; the caller's ordering of ``hashes`` is invisible.
    Every image lands in exactly one suggestion — that is a property of the
    substrate, not a claim that the wall partitions cleanly, and it is why the
    person prunes before naming.

    Raises:
        SetwallError: If fewer images than ``k`` were supplied.
    """
    groups = deterministic_groups(matrix, hashes, k)
    return [
        WorldSuggestion(medoid_hash=g.medoid_hash, hashes=tuple(g.hashes)) for g in groups
    ]


def _clean_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        raise SetwallError("A world needs a name — that is the part only you can supply.")
    return cleaned


def _clean_hashes(hashes: list[str]) -> list[str]:
    """Drop blanks and duplicates while keeping the caller's order."""
    seen: set[str] = set()
    out: list[str] = []
    for h in hashes:
        if h and h not in seen:
            seen.add(h)
            out.append(h)
    return out


async def _world_from(store: ProjectStore, collection: Collection) -> World:
    hashes = tuple(sorted(await store.hashes_in(collection.id)))
    return World(id=collection.id, name=collection.name, hashes=hashes)


async def _world_collection(store: ProjectStore, project: str, name: str) -> Collection:
    """The collection behind a world, or an error that lists the real ones.

    A typo must be loud. Returning "no such world, so no filter" would quietly
    widen a scoped selection back to the whole wall.
    """
    existing = await store.collection_by_name(project, name)
    if existing is not None and existing.role is Role.WORLD:
        return existing
    known = [w.name for w in await list_worlds(store, project)]
    raise SetwallError(
        f"No world named {name!r} in project {project!r}. "
        f"Worlds: {', '.join(known) or 'none yet'}"
    )


async def list_worlds(store: ProjectStore, project: str) -> list[World]:
    """Every world in a project, oldest first, with full membership."""
    loaded = await store.get(project)
    return [
        await _world_from(store, c) for c in loaded.collections if c.role is Role.WORLD
    ]


async def get_world(store: ProjectStore, project: str, name: str) -> World:
    """One world by name.

    Raises:
        SetwallError: If the project has no world with that name.
    """
    return await _world_from(store, await _world_collection(store, project, name))


async def create_world(
    store: ProjectStore, project: str, name: str, hashes: list[str]
) -> World:
    """Bring a world into being: a person's name over an explicit set of hashes.

    Creating a world that already exists adds the hashes to it, so confirming
    a suggestion twice is harmless. Creating one whose name belongs to a
    role-tagged collection is refused: the store's upsert would otherwise turn
    "Leads" (a character slot) into a world without anyone asking.

    Raises:
        SetwallError: On an empty name, or a name already used by a non-world
            collection in this project.
    """
    name = _clean_name(name)
    existing = await store.collection_by_name(project, name)
    if existing is not None and existing.role is not Role.WORLD:
        raise SetwallError(
            f"{name!r} is already a {existing.role.value} collection in {project!r}; "
            f"pick another name for the world."
        )
    collection = existing or await store.create_collection(project, name, Role.WORLD)
    added = await store.assign(collection.id, _clean_hashes(hashes), assigned_by="user")
    logger.info("World %r in %s: %d image(s) filed by the user", name, project, added)
    return await _world_from(store, collection)


async def rename_world(
    store: ProjectStore, project: str, old_name: str, new_name: str
) -> World:
    """Rename a world; membership is untouched.

    Raises:
        SetwallError: If the world does not exist, the new name is empty, or
            the new name is already taken in this project.
    """
    new_name = _clean_name(new_name)
    collection = await _world_collection(store, project, old_name)
    if new_name != collection.name:
        await store.rename_collection(collection.id, new_name)
    return await get_world(store, project, new_name)


async def add_to_world(
    store: ProjectStore, project: str, name: str, hashes: list[str]
) -> World:
    """File more images into a world. Already-present hashes are a no-op."""
    collection = await _world_collection(store, project, name)
    await store.assign(collection.id, _clean_hashes(hashes), assigned_by="user")
    return await _world_from(store, collection)


async def remove_from_world(
    store: ProjectStore, project: str, name: str, hashes: list[str]
) -> World:
    """Take images out of a world. The images themselves are untouched."""
    collection = await _world_collection(store, project, name)
    await store.unassign(collection.id, _clean_hashes(hashes))
    return await _world_from(store, collection)


async def scope_hashes(
    store: ProjectStore,
    project: str,
    world_names: list[str] | None,
    wall: list[str] | None = None,
) -> list[str]:
    """The candidate pool for a world-scoped selection.

    The union of the named worlds. An empty ``world_names`` means the whole
    wall — no narrowing at all — which is why ``wall`` exists: pass the hashes
    ``_board_hashes`` already returned for this account and the result is that
    list filtered (order preserved), or that list unchanged when no worlds are
    named. Without a wall there is nothing to fall back on, so no names yields
    an empty pool rather than a guess; this module never reads pins.

    Only ever narrows: a hash a world holds but the wall does not is dropped,
    because the wall is what tenancy allowed and membership rows must not
    override that.

    Raises:
        SetwallError: If any name is not a world of this project. A misspelt
            world must not silently become "everything".
    """
    names = [n for n in (world_names or []) if n and n.strip()]
    if not names:
        return list(wall) if wall is not None else []

    ids = [(await _world_collection(store, project, n)).id for n in names]
    members = await store.hashes_in_any(ids)
    if wall is None:
        return members
    allowed = set(members)
    return [h for h in wall if h in allowed]
