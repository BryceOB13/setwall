"""The knowledge registry — community recipes and bridge destinations as data.

Two TOML files, same doctrine as ``generation/providers.toml``: facts live in
tables, every row carries provenance and a confidence mark, and the loader
VALIDATES AT LOAD — an unmappable value raises, it never silently drops. That
includes types (a quoted "false" is not a boolean), unknown keys (a typo'd
``guard`` must not silently vanish), and the file's ``schema_version``.

Why two files and not one:

* ``recipes.toml`` is *how* — community workflows (mined from tutorials and
  threads, or distilled corpora) encoded as typed steps the recipe runner
  (not yet wired; see docs/KNOWLEDGE_SCHEMA.md "Deliberately NOT built") will
  execute for the user. Recipes are refutable: a wrong recipe is marked
  ``refuted = true`` with a note instead of being deleted — history stays
  legible.
* ``destinations.toml`` is *where* — the ingestion surface of each external
  tool (transport, URL-fetch constraints, automation posture), from a 2026-08-30
  survey of integration surfaces. ``export_selection`` is the intended reader
  — not yet built; until it lands these rows are documentation with a loader.

Cross-plane checks at load: a recipe emission may only name a destination
that exists; a destination marked ``hostile`` may never carry an automated
transport (enforced here AND in tests); an emission's
``max_refs`` may not exceed its destination's cap when both are declared.
"""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

logger = logging.getLogger(__name__)

_RECIPES_PATH = Path(__file__).parent / "recipes.toml"
_DESTINATIONS_PATH = Path(__file__).parent / "destinations.toml"

SCHEMA_VERSION = 1


class StepKind(StrEnum):
    """The recipe triage: who performs a recipe step."""

    DETERMINISTIC = "deterministic"  # plain code, no model
    GENERATE = "generate"  # a generation on the user's keys, via routing
    JUDGE = "judge"  # vision/LLM judgment (same machinery as curate=true)


class Confidence(StrEnum):
    """Carried through from corpus marks; surfaced to users, never hidden."""

    HIGH = "high"
    MED = "med"
    LOW = "low"


class Provenance(StrEnum):
    DISTILLED_CORPUS = "distilled-corpus"  # maintained multi-source distillation
    EXA_YOUTUBE = "exa-youtube"  # mined tutorial transcript(s)
    COMMUNITY_THREAD = "community-thread"  # Reddit/HN/forum thread(s)
    FLEET_PROBE = "fleet-probe"  # our own live probe of docs/APIs
    OWNER = "owner"  # owner decision or in-house measurement


class Popularity(StrEnum):
    WIDESPREAD = "widespread"
    KNOWN = "known"
    FRINGE = "fringe"


class BuildStatus(StrEnum):
    """Honest build status against the current codebase — not aspiration."""

    SHIPPED = "shipped"
    CLOSE = "close"
    MISSING = "missing"


class Transport(StrEnum):
    """How pixels physically reach a destination."""

    API_URL = "api_url"  # destination fetches our public HTTPS URLs
    MCP = "mcp"  # official MCP server chained in the agent session
    HTTP_POST = "http_post"  # we POST bytes to an endpoint the user runs
    FOLDER_DRAG = "folder_drag"  # export bundle; the human drags it in
    CLIPBOARD = "clipboard"  # clipboard dealer; the human pastes
    URL_STRING = "url_string"  # emitted text the user pastes (e.g. --sref)


# Transports a machine performs without a human doing each in-app action.
AUTOMATED_TRANSPORTS = frozenset(
    {Transport.API_URL, Transport.MCP, Transport.HTTP_POST}
)


class TosPosture(StrEnum):
    """How a destination may be driven. The field name is historical; the
    values describe behaviour."""

    CLEAN = "clean"  # documented programmatic path
    # No import API. A person performs the in-app steps; the ui_operator
    # agent acts only behind its approval gate before any submit.
    MANUAL_ONLY = "manual_only"
    # Never operated: no automated transport (checked at load), and
    # ui_operator refuses the row.
    HOSTILE = "hostile"


class EmissionKind(StrEnum):
    """The machine-executable shape of an emission.

    ``shape`` on the emission stays as human documentation; ``kind`` is what
    an exporter switches on. Typed now, while every producer is in-repo —
    retrofitting under a live exporter would be the breaking change.
    """

    URL_WEIGHT_STRING = "url_weight_string"  # e.g. --sref url::w; {url,strength}
    RANKED_FILE_BUNDLE = "ranked_file_bundle"  # NN_role files + sheet + cheatsheet
    URI_OBJECT_LIST = "uri_object_list"  # [{uri: ...}, ...] API arrays
    HTTP_MULTIPART = "http_multipart"  # multipart POST per file
    CLIPBOARD_SEQUENCE = "clipboard_sequence"  # ranked refs dealt one at a time
    MCP_PUSH = "mcp_push"  # chained official MCP tool calls
    ORDINAL_SLOTS = "ordinal_slots"  # slot position = @Image1-style ordinal
    TIMELINE_OTIO = "timeline_otio"  # .otio + .edl beside the MP4 (timeline.py)


@dataclass(frozen=True)
class RecipeStep:
    kind: StepKind
    does: str
    model_hint: str | None = None  # advisory routing hint, never a hard bind
    confidence: Confidence | None = None  # per-step override; None = row's mark


@dataclass(frozen=True)
class Emission:
    """How a recipe's output is expressed for one destination."""

    destination: str
    kind: EmissionKind
    shape: str  # human-readable contract, e.g. "@Image ordinals, max 4"
    max_refs: int | None = None  # narrowing override; never exceeds the
    # destination's own cap (validated at load)


@dataclass(frozen=True)
class Recipe:
    key: str
    title: str
    intent: tuple[str, ...]
    steps: tuple[RecipeStep, ...]
    confidence: Confidence
    provenance: Provenance
    source: str
    status: BuildStatus
    popularity: Popularity
    gap: str | None = None  # demand cluster it answers, if any
    inputs: tuple[str, ...] = ()
    produces_block: str | None = None  # locked_blocks.block_type it yields
    guards: tuple[str, ...] = ()
    emissions: tuple[Emission, ...] = ()
    refuted: bool = False
    refuted_note: str | None = None

    @property
    def credit_cost(self) -> int:
        """Credits a run of this recipe costs: one per judge step, nothing else.

        The step taxonomy is the price list. ``deterministic`` steps are local
        compute over profile data — the same arithmetic as the fallback chain,
        which never touches the network — so charging for them would repeat
        the mistake the 2026-08-31 shot-plan repricing corrected. ``generate``
        steps run on the caller's own provider keys and are never resold
        (settled decision). ``judge`` steps spend Setwall's Anthropic key,
        exactly as ``curate=true`` does at 1 credit, so they are the unit.

        A recipe that is pure sequencing therefore costs nothing to run: most
        of the community's pain is dialect and ordering, and that is free.
        """
        return sum(1 for step in self.steps if step.kind is StepKind.JUDGE)


@dataclass(frozen=True)
class Destination:
    key: str
    title: str
    transport: Transport
    tos_posture: TosPosture
    sanctioned: bool
    verified: bool
    source: str
    notes: str = ""
    endpoint_template: str | None = None
    url_requirements: tuple[str, ...] = ()
    naming_convention: str | None = None
    max_refs: int | None = None  # the destination's own cap, where it has one
    probed_at: str | None = None  # ISO date of the probe backing this row
    retired: bool = False  # endpoints rot; retire, don't delete
    retired_note: str | None = None


@dataclass(frozen=True)
class Advisory:
    """Corpus-wide working figures that outrank advertised limits.

    Advertised reference caps run 3-4 up through claims of 50; the corpus's
    settled figure is that identity degrades past 3-4 references and past two
    distinct identities in frame. These are ADVISORY soft caps for the
    selection layer (not yet consuming them); a measured per-profile override
    wins when one exists.
    """

    effective_k_default: int
    max_identities_default: int
    confidence: Confidence
    source: str


# ─── allowed keys: an unknown key is a typo or a schema change, never noise ──

_RECIPE_KEYS = frozenset(
    {
        "title", "intent", "steps", "confidence", "provenance", "source",
        "status", "popularity", "gap", "inputs", "produces_block", "guards",
        "emission", "refuted", "refuted_note",
    }
)
_STEP_KEYS = frozenset({"kind", "does", "model_hint", "confidence"})
_EMISSION_KEYS = frozenset({"kind", "shape", "max_refs"})
_DESTINATION_KEYS = frozenset(
    {
        "title", "transport", "tos_posture", "sanctioned", "verified",
        "source", "notes", "endpoint_template", "url_requirements",
        "naming_convention", "max_refs", "probed_at", "retired",
        "retired_note",
    }
)
_ADVISORY_KEYS = frozenset(
    {"effective_k_default", "max_identities_default", "confidence", "source"}
)


@dataclass(frozen=True)
class KnowledgeRegistry:
    recipes: dict[str, Recipe]
    destinations: dict[str, Destination]
    advisory: Advisory

    @classmethod
    def load(
        cls,
        recipes_path: Path | None = None,
        destinations_path: Path | None = None,
    ) -> KnowledgeRegistry:
        rp = recipes_path or _RECIPES_PATH
        dp = destinations_path or _DESTINATIONS_PATH
        with open(dp, "rb") as f:
            dest_raw = tomllib.load(f)
        with open(rp, "rb") as f:
            rec_raw = tomllib.load(f)

        _check_schema_version(dest_raw, str(dp))
        _check_schema_version(rec_raw, str(rp))
        _reject_unknown(
            dest_raw, {"schema_version", "destination"}, f"{dp} (top level)"
        )
        _reject_unknown(
            rec_raw, {"schema_version", "advisory", "recipe"}, f"{rp} (top level)"
        )

        destinations = {
            key: _destination_from_toml(key, body)
            for key, body in dest_raw.get("destination", {}).items()
        }
        if not destinations:
            raise ValueError(f"{dp} defines no destinations")

        advisory = _advisory_from_toml(rec_raw)
        recipes = {
            key: _recipe_from_toml(key, body)
            for key, body in rec_raw.get("recipe", {}).items()
        }
        if not recipes:
            raise ValueError(f"{rp} defines no recipes")

        _cross_validate(recipes, destinations)
        _warn_stale_model_hints(recipes)

        logger.info(
            "Knowledge registry loaded: %d recipes, %d destinations",
            len(recipes),
            len(destinations),
        )
        return cls(recipes=recipes, destinations=destinations, advisory=advisory)

    def active_recipes(self) -> list[Recipe]:
        return [r for r in self.recipes.values() if not r.refuted]

    def active_destinations(self) -> list[Destination]:
        return [d for d in self.destinations.values() if not d.retired]


def _cross_validate(
    recipes: dict[str, Recipe], destinations: dict[str, Destination]
) -> None:
    # A never-operate row cannot carry an automated transport. Enforced where
    # the data loads; the test is a second net, not the only one.
    for dest in destinations.values():
        if dest.tos_posture is TosPosture.HOSTILE and (
            dest.transport in AUTOMATED_TRANSPORTS
        ):
            raise ValueError(
                f"destination {dest.key!r} is tos_posture=hostile but carries "
                f"automated transport {dest.transport.value!r} — a hostile "
                "row is never operated and must not gain automation"
            )

    for recipe in recipes.values():
        for em in recipe.emissions:
            emitted_to = destinations.get(em.destination)
            if emitted_to is None:
                raise ValueError(
                    f"recipe {recipe.key!r} emits to unknown destination "
                    f"{em.destination!r}; destinations.toml defines "
                    f"{sorted(destinations)}"
                )
            if (
                em.max_refs is not None
                and emitted_to.max_refs is not None
                and em.max_refs > emitted_to.max_refs
            ):
                raise ValueError(
                    f"recipe {recipe.key!r} emission to {em.destination!r} "
                    f"declares max_refs={em.max_refs} above the destination's "
                    f"own cap {emitted_to.max_refs}"
                )

    # A produced block must be a type the block store accepts.
    from .blocks import BlockType  # local import; blocks has no dep on us

    for recipe in recipes.values():
        if recipe.produces_block is not None:
            try:
                BlockType(recipe.produces_block)
            except ValueError as exc:
                raise ValueError(
                    f"recipe {recipe.key!r} produces unknown block type "
                    f"{recipe.produces_block!r}"
                ) from exc


def _warn_stale_model_hints(recipes: dict[str, Recipe]) -> None:
    """model_hint is advisory, so a stale one WARNS rather than raises —
    but in a codebase whose endpoints rot fast, silence would be worse."""
    try:
        from setwall.generation.registry import get_registry

        known = {p.key for p in get_registry().all()}
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("could not cross-check model_hints: %s", exc)
        return
    for recipe in recipes.values():
        for step in recipe.steps:
            if step.model_hint is not None and step.model_hint not in known:
                logger.warning(
                    "recipe %r step hints at model %r which is not in "
                    "providers.toml — hint is stale or the profile moved",
                    recipe.key,
                    step.model_hint,
                )


def _check_schema_version(raw: dict[str, Any], where: str) -> None:
    version = raw.get("schema_version")
    if version is None:
        raise ValueError(f"{where}: missing schema_version")
    if not _is_int(version) or version != SCHEMA_VERSION:
        raise ValueError(
            f"{where}: schema_version {version!r} not supported "
            f"(this loader reads version {SCHEMA_VERSION})"
        )


def _reject_unknown(body: dict[str, Any], allowed: frozenset[str] | set[str], row: str) -> None:
    unknown = set(body) - set(allowed)
    if unknown:
        raise ValueError(
            f"{row}: unknown field(s) {sorted(unknown)} — a typo'd field "
            f"would otherwise silently vanish; allowed: {sorted(allowed)}"
        )


def _is_int(value: Any) -> bool:
    # bool is an int subclass; a TOML `true` must not pass as 1.
    return isinstance(value, int) and not isinstance(value, bool)


def _require(body: dict[str, Any], key: str, row: str) -> Any:
    if key not in body:
        raise ValueError(f"{row}: missing required field {key!r}")
    return body[key]


def _req_str(body: dict[str, Any], key: str, row: str) -> str:
    value = _require(body, key, row)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{row}: {key} must be a non-empty string")
    return value


def _req_bool(body: dict[str, Any], key: str, row: str) -> bool:
    value = _require(body, key, row)
    if not isinstance(value, bool):
        raise ValueError(
            f"{row}: {key} must be a TOML boolean, got {type(value).__name__} "
            f"{value!r}"
        )
    return value


def _opt_bool(body: dict[str, Any], key: str, row: str, default: bool) -> bool:
    if key not in body:
        return default
    return _req_bool(body, key, row)


def _opt_str(body: dict[str, Any], key: str, row: str) -> str | None:
    value = body.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{row}: {key} must be a string, got {type(value).__name__}")
    return value


def _opt_pos_int(body: dict[str, Any], key: str, row: str) -> int | None:
    value = body.get(key)
    if value is None:
        return None
    if not _is_int(value) or value < 1:
        raise ValueError(f"{row}: {key} must be a positive integer")
    return cast("int", value)


def _str_tuple(value: Any, row: str, key: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{row}: {key} must be a list of strings")
    return tuple(value)


def _recipe_from_toml(key: str, body: dict[str, Any]) -> Recipe:
    row = f"recipe.{key}"
    _reject_unknown(body, _RECIPE_KEYS, row)

    steps_raw = _require(body, "steps", row)
    if not isinstance(steps_raw, list) or not steps_raw:
        raise ValueError(f"{row}: steps must be a non-empty list")
    steps = []
    for i, s in enumerate(steps_raw):
        srow = f"{row}: step {i}"
        if not isinstance(s, dict):
            raise ValueError(f"{srow} must be a table")
        _reject_unknown(s, _STEP_KEYS, srow)
        try:
            kind = StepKind(s["kind"])
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"{srow} kind must be one of {[k.value for k in StepKind]}"
            ) from exc
        does = s.get("does", "")
        if not isinstance(does, str) or not does:
            raise ValueError(f"{srow} has no 'does'")
        step_conf = _opt_str(s, "confidence", srow)
        steps.append(
            RecipeStep(
                kind=kind,
                does=does,
                model_hint=_opt_str(s, "model_hint", srow),
                confidence=Confidence(step_conf) if step_conf else None,
            )
        )

    emissions = []
    emission_raw = body.get("emission", {})
    if not isinstance(emission_raw, dict):
        raise ValueError(f"{row}: emission must be a table of destination tables")
    for dest_key, em in emission_raw.items():
        erow = f"{row}: emission.{dest_key}"
        if not isinstance(em, dict):
            raise ValueError(f"{erow} must be a table")
        _reject_unknown(em, _EMISSION_KEYS, erow)
        try:
            ekind = EmissionKind(_require(em, "kind", erow))
        except ValueError as exc:
            raise ValueError(
                f"{erow}: kind must be one of {[k.value for k in EmissionKind]}"
            ) from exc
        emissions.append(
            Emission(
                destination=dest_key,
                kind=ekind,
                shape=_req_str(em, "shape", erow),
                max_refs=_opt_pos_int(em, "max_refs", erow),
            )
        )

    try:
        return Recipe(
            key=key,
            title=_req_str(body, "title", row),
            intent=_str_tuple(_require(body, "intent", row), row, "intent"),
            steps=tuple(steps),
            confidence=Confidence(_req_str(body, "confidence", row)),
            provenance=Provenance(_req_str(body, "provenance", row)),
            source=_req_str(body, "source", row),
            status=BuildStatus(_req_str(body, "status", row)),
            popularity=Popularity(_req_str(body, "popularity", row)),
            gap=_opt_str(body, "gap", row),
            inputs=_str_tuple(body.get("inputs", []), row, "inputs"),
            produces_block=_opt_str(body, "produces_block", row),
            guards=_str_tuple(body.get("guards", []), row, "guards"),
            emissions=tuple(emissions),
            refuted=_opt_bool(body, "refuted", row, False),
            refuted_note=_opt_str(body, "refuted_note", row),
        )
    except ValueError as exc:
        # Re-raise enum coercion failures with the row named.
        raise ValueError(f"{row}: {exc}") from exc


def _destination_from_toml(key: str, body: dict[str, Any]) -> Destination:
    row = f"destination.{key}"
    _reject_unknown(body, _DESTINATION_KEYS, row)
    try:
        return Destination(
            key=key,
            title=_req_str(body, "title", row),
            transport=Transport(_req_str(body, "transport", row)),
            tos_posture=TosPosture(_req_str(body, "tos_posture", row)),
            sanctioned=_req_bool(body, "sanctioned", row),
            verified=_req_bool(body, "verified", row),
            source=_req_str(body, "source", row),
            notes=body.get("notes", "") if isinstance(body.get("notes", ""), str) else "",
            endpoint_template=_opt_str(body, "endpoint_template", row),
            url_requirements=_str_tuple(
                body.get("url_requirements", []), row, "url_requirements"
            ),
            naming_convention=_opt_str(body, "naming_convention", row),
            max_refs=_opt_pos_int(body, "max_refs", row),
            probed_at=_opt_str(body, "probed_at", row),
            retired=_opt_bool(body, "retired", row, False),
            retired_note=_opt_str(body, "retired_note", row),
        )
    except ValueError as exc:
        raise ValueError(f"{row}: {exc}") from exc


def _advisory_from_toml(raw: dict[str, Any]) -> Advisory:
    body = raw.get("advisory")
    if not body:
        raise ValueError("recipes.toml: missing [advisory] block")
    row = "advisory"
    _reject_unknown(body, _ADVISORY_KEYS, row)
    ek = _require(body, "effective_k_default", row)
    mi = _require(body, "max_identities_default", row)
    if not _is_int(ek) or ek < 1 or not _is_int(mi) or mi < 1:
        raise ValueError("advisory: caps must be positive integers (not booleans)")
    return Advisory(
        effective_k_default=ek,
        max_identities_default=mi,
        confidence=Confidence(_req_str(body, "confidence", row)),
        source=_req_str(body, "source", row),
    )


_registry: KnowledgeRegistry | None = None


def get_knowledge(*, reload: bool = False) -> KnowledgeRegistry:
    global _registry
    if _registry is None or reload:
        _registry = KnowledgeRegistry.load()
    return _registry
