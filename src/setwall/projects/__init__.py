"""Projects, their sources, and the role-tagged collections that subdivide them.

A project is what a person is making. Sources are where its images came from.
Collections say what groups of images are *for* — and roles double as slots a
generation request can ask to have filled. Worlds are the collections a person
named as neighbourhoods of the wall; they narrow a selection before ranking.
"""

from __future__ import annotations

from .roles import RoleSuggestion, RoleTagger
from .store import (
    LOCAL_OWNER_ID,
    Collection,
    Project,
    ProjectStore,
    Role,
    SourceType,
    Tenant,
    slugify,
)
from .worlds import (
    World,
    WorldSuggestion,
    add_to_world,
    create_world,
    get_world,
    list_worlds,
    remove_from_world,
    rename_world,
    scope_hashes,
    suggest_worlds,
)

__all__ = [
    "LOCAL_OWNER_ID",
    "Collection",
    "Project",
    "ProjectStore",
    "Role",
    "RoleSuggestion",
    "RoleTagger",
    "SourceType",
    "Tenant",
    "World",
    "WorldSuggestion",
    "add_to_world",
    "create_world",
    "get_world",
    "list_worlds",
    "remove_from_world",
    "rename_world",
    "scope_hashes",
    "slugify",
    "suggest_worlds",
]
