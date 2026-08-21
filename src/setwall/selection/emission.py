"""What the destination actually receives — the emission preview.

Two claims carry this product: the ordered reference SET is the unit of craft,
and ORDER is the instruction. Destinations address references positionally —
Kling's Elements as ``@Image1``, Runway's ``promptText`` as ``image_1``,
Midjourney as a ``--sref`` string whose weights fall off by rank — and they
weight the early slots hardest. The ranker has produced that order since the
beginning. Nothing ever *showed* it: a caller got six URLs in a list and had to
take on faith that position meant anything at all.

This module is the first consumer of the knowledge plane outside its own tests.
``preview_emission`` reads the ``ordered_refs`` recipe's :class:`Emission` rows
and renders, per destination, the literal text or structure that destination
receives, so a person can read the instruction before spending a render on it.
Per-destination behaviour is read from ``recipes.toml`` and ``destinations.toml``
— the handle style, the cap, the field names — never hardcoded from memory of
how a tool behaved. That is the same doctrine ``providers.toml`` already holds:
endpoints rot, and a fact that lives in code rots silently.

Two numbering conventions are load-bearing and are kept apart on purpose:

* ``position`` is the payload's own **0-based** slot, exactly as ``ScoredImage``
  reports it and exactly what ``record_selection_feedback`` keys on.
* ``ordinal`` is the destination's **1-based** handle. ``@Image1`` is the first
  reference, which is ``position`` 0.

They are not always ``ordinal == position + 1``. ``select_references`` omits any
image whose hash is missing from the board's refs, so the served list can carry
gaps in ``position``; the emitted slots never do. Deriving either number from
the other would mis-address a slot in silence — this repo has already paid for
one off-by-one in the propensity log, and the convention is documented at both
ends for that reason.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from ..knowledge.registry import (
    Advisory,
    Destination,
    Emission,
    EmissionKind,
    get_knowledge,
)

logger = logging.getLogger(__name__)

RECIPE_KEY = "ordered_refs"

# The scraper falls back to .jpg when neither the content type nor the URL names
# an extension; a bundle filename has to agree with the file on disk, so the
# fallback is the same one rather than a second opinion.
DEFAULT_EXTENSION = ".jpg"

# Slot roles in a ranked bundle are POSITIONAL labels — which slot this is — not
# content judgments about the picture. Roles are ranked, never auto-assigned
# (settled decision: a wrong role silently corrupts the generation that fills
# the slot from it), so a caller who knows the real role passes it on the image
# and we use it; otherwise the filename says only where the file sits.
LEAD_SLOT_ROLE = "hero"
SUPPORTING_SLOT_ROLE = "ref"

# Field named by krea's emission shape: "image_style_references as {url,
# strength} pairs". Detected in the shape before use, so a shape that stops
# naming it falls through to the generic weighted-URL rendering instead of
# emitting a field the API no longer has.
_KREA_FIELD = "image_style_references"


class UnknownDestinationError(ValueError):
    """A destination that the ordered_refs recipe does not emit to.

    A ``ValueError`` because it is a bad argument, not a provider failure —
    and the message always names the destinations that do exist, because the
    caller's next move is to pick one of them.
    """


def preview_emission(selection: dict[str, Any], destination: str) -> dict[str, Any]:
    """Show what ``destination`` receives for this selection, before sending it.

    Args:
        selection: A ``select_references`` payload. Its ``images`` list carries
            ``position`` (0-based), ``url``, ``local_path`` and ``why``; an
            optional ``role`` per image is used for bundle filenames when the
            caller has one.
        destination: A destination key the ``ordered_refs`` recipe emits to.

    Returns:
        ``destination``, ``kind``, ``shape`` (the emission's own contract text),
        ``applied_cap`` (``None`` when nothing caps this destination),
        ``dropped`` (how many references the cap removed), ``slots`` — one per
        emitted reference with ``position``, ``ordinal``, ``ordinal_label``,
        ``url`` and ``why`` — ``rendered``, the literal text or structure the
        destination receives, and ``notes``, anything a person must be told.

    Raises:
        UnknownDestinationError: If ``destination`` is not one this recipe emits
            to. The message names every valid one.
        ValueError: If the payload is a ``select_references`` error response, or
            a slot needed for a URL-fetching destination has no URL.
    """
    knowledge = get_knowledge()
    recipe = knowledge.recipes.get(RECIPE_KEY)
    if recipe is None:  # pragma: no cover - the loader raises before this
        raise ValueError(f"recipes.toml defines no {RECIPE_KEY!r} recipe")

    emission = next(
        (em for em in recipe.emissions if em.destination == destination), None
    )
    if emission is None:
        valid = sorted(em.destination for em in recipe.emissions)
        raise UnknownDestinationError(
            f"unknown emission destination {destination!r} — recipe "
            f"{RECIPE_KEY!r} emits to: {', '.join(valid)}"
        )

    return build_preview(
        selection,
        emission,
        knowledge.destinations.get(destination),
        knowledge.advisory,
    )


def build_preview(
    selection: dict[str, Any],
    emission: Emission,
    destination: Destination | None = None,
    advisory: Advisory | None = None,
) -> dict[str, Any]:
    """Render one emission over one selection payload.

    Split out from :func:`preview_emission` so a new emission row can be
    rendered — and tested — without first being merged into ``recipes.toml``.

    Args:
        selection: A ``select_references`` payload.
        emission: The emission whose kind and shape decide the rendering.
        destination: The matching destination row, when one exists; it carries
            the endpoint template, the naming convention and its own cap.
        advisory: Corpus soft caps, surfaced as a note when the set exceeds them.
    """
    images = _payload_images(selection)
    notes: list[str] = []

    applied_cap = _effective_cap(emission, destination)
    dropped = 0
    if applied_cap is not None and len(images) > applied_cap:
        dropped = len(images) - applied_cap
        # Never silently drop: the caller ranked these, and the ones that fall
        # off the end are the ones they are most likely to want moved up.
        notes.append(
            f"{dropped} of {len(images)} references dropped: "
            f"{emission.destination} takes {applied_cap}. The cut is from the "
            f"end of the order, so positions "
            f"{', '.join(str(img['position']) for img in images[applied_cap:])} "
            f"never reach the model."
        )
        images = images[:applied_cap]

    rows = _rows(images)
    labels, rendered = _EMITTERS[emission.kind](emission.shape, destination, rows)

    if advisory is not None and len(rows) > advisory.effective_k_default:
        notes.append(
            f"advisory ({advisory.confidence.value} confidence): the corpus "
            f"working figure is {advisory.effective_k_default} effective "
            f"references — {len(rows)} are being sent. Source: {advisory.source}"
        )

    slots = [
        {
            "position": row["position"],
            "ordinal": row["ordinal"],
            "ordinal_label": label,
            "url": row["url"],
            "why": row["why"],
        }
        for row, label in zip(rows, labels, strict=True)
    ]
    gapped = [s for s in slots if s["ordinal"] != s["position"] + 1]
    if gapped:
        notes.append(
            f"{len(gapped)} slot(s) have an ordinal that is not position + 1: "
            "the payload skipped an image whose hash had no stored reference. "
            "Address the model by ordinal; key feedback by position."
        )

    logger.info(
        "Emission preview for %s: %d slot(s), %d dropped, kind=%s",
        emission.destination,
        len(slots),
        dropped,
        emission.kind.value,
    )
    return {
        "destination": emission.destination,
        "kind": emission.kind.value,
        "shape": emission.shape,
        "applied_cap": applied_cap,
        "dropped": dropped,
        "slots": slots,
        "rendered": rendered,
        "notes": notes,
    }


def explain_order(selection: dict[str, Any]) -> list[str]:
    """Say, per slot, why it sits where it sits — in words a person reads.

    The lead line states the principle, because the whole point of showing the
    order is that the reader learns position is an instruction rather than an
    arbitrary list index. The rest is each image's own ``why`` from the ranker,
    which is already one sentence a person can disagree with.

    Args:
        selection: A ``select_references`` payload.

    Returns:
        Lines in wire order, the principle first.
    """
    rows = _rows(_payload_images(selection))
    lines = [
        "Order is the instruction: early slots weigh hardest. Destinations "
        "address references by position and give the earliest the loudest "
        "voice, so slot 1 is a decision, not a list index."
    ]
    if not rows:
        lines.append("No references in this selection — nothing is being sent.")
        return lines

    total = len(rows)
    for row in rows:
        line = f"Slot {row['ordinal']} of {total} — {row['why'] or 'no reason recorded'}"
        if row["ordinal"] != row["position"] + 1:
            # Surfaced rather than smoothed over: the feedback loop keys on the
            # payload position, so a reader comparing the two must see both.
            line += f" (selection position {row['position']})"
        lines.append(line)
    return lines


# ─── payload reading ────────────────────────────────────────────────────────


def _payload_images(selection: dict[str, Any]) -> list[dict[str, Any]]:
    """Pull the served images out of a ``select_references`` payload, in order.

    Order comes from ``position``, never from list order: the payload is built
    by a comprehension that can skip images, and trusting the list would put a
    re-serialized payload's slots wherever a JSON round-trip left them.
    """
    if not isinstance(selection, dict):
        raise ValueError(
            f"selection must be a select_references payload dict, got "
            f"{type(selection).__name__}"
        )
    if selection.get("error"):
        raise ValueError(
            f"this is a select_references ERROR response, not a selection: "
            f"{selection.get('message') or selection.get('error')}"
        )

    raw = selection.get("images")
    if raw is None:
        nested = selection.get("selection")
        if isinstance(nested, dict):
            raw = nested.get("images")
    if raw is None:
        raise ValueError(
            "selection payload has no 'images' — pass the whole "
            "select_references response"
        )
    if not isinstance(raw, list):
        raise ValueError(f"selection['images'] must be a list, got {type(raw).__name__}")

    images: list[dict[str, Any]] = []
    for i, img in enumerate(raw):
        if not isinstance(img, dict):
            raise ValueError(f"selection['images'][{i}] must be a dict")
        position = img.get("position")
        if not isinstance(position, int) or isinstance(position, bool) or position < 0:
            raise ValueError(
                f"selection['images'][{i}] has position {position!r}; positions "
                "are 0-based integers and carry the whole meaning of the order"
            )
        images.append(dict(img))

    positions = [img["position"] for img in images]
    if len(set(positions)) != len(positions):
        raise ValueError(f"duplicate positions in selection: {sorted(positions)}")
    images.sort(key=lambda img: img["position"])
    return images


def _rows(images: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach the destination-facing ordinal to each payload image.

    ``ordinal`` is 1-based and contiguous over what is actually emitted;
    ``position`` stays exactly as the payload reported it.
    """
    return [
        {
            "position": img["position"],
            "ordinal": i + 1,
            "url": str(img.get("url") or ""),
            "local_path": str(img.get("local_path") or ""),
            "role": str(img.get("role") or "") or None,
            "why": str(img.get("why") or ""),
        }
        for i, img in enumerate(images)
    ]


def _effective_cap(emission: Emission, destination: Destination | None) -> int | None:
    """The smallest cap that applies: the emission's, the destination's, or none.

    Both are honoured even though the loader already refuses an emission cap
    above its destination's — a destination whose cap tightens on a re-probe
    must not be over-sent because a recipe row still carries the old number.
    """
    caps = [c for c in (emission.max_refs, getattr(destination, "max_refs", None)) if c]
    return min(caps) if caps else None


def _require_urls(rows: list[dict[str, Any]], destination: str) -> None:
    """Refuse to render a URL transport for a slot that has no URL.

    Emitting ``--sref ::100`` or ``{"uri": ""}`` would look like an emission and
    behave like a dropped reference.
    """
    missing = [row["ordinal"] for row in rows if not row["url"]]
    if missing:
        raise ValueError(
            f"{destination} fetches our URLs, but slot(s) {missing} have none — "
            "the images must be hosted before this emission can be sent"
        )


# ─── filenames ──────────────────────────────────────────────────────────────


def _extension(row: dict[str, Any]) -> str:
    """The file extension for a bundled reference, from what we already hold."""
    for candidate in (row["local_path"], row["url"].split("?")[0]):
        suffix = Path(candidate).suffix
        if suffix and len(suffix) <= 5:
            return suffix
    return DEFAULT_EXTENSION


def _slot_role(row: dict[str, Any]) -> str:
    """The role token in a bundle filename — the caller's, or the slot's own."""
    if row["role"]:
        return re.sub(r"[^a-z0-9]+", "-", row["role"].lower()).strip("-") or SUPPORTING_SLOT_ROLE
    return LEAD_SLOT_ROLE if row["ordinal"] == 1 else SUPPORTING_SLOT_ROLE


def _bundle_filename(row: dict[str, Any]) -> str:
    """``NN_role.ext``, zero-padded by selection rank — export_bundle's convention."""
    return f"{row['ordinal']:02d}_{_slot_role(row)}{_extension(row)}"


# ─── per-kind rendering ─────────────────────────────────────────────────────
#
# One function per EmissionKind, each returning (ordinal_labels, rendered).
# Every destination-specific token — the "@Image" prefix, the "--sref" flag,
# the multipart field names — is read out of the emission's `shape` or the
# destination row, so the data stays the single source of truth.


def _rank_weights(n: int) -> list[float]:
    """Harmonic decay by rank: slot 1 gets 1.0, slot 2 half, slot 3 a third.

    The only thing the data settles is that weights decay by selection rank
    (both url_weight_string shapes say so) and, for krea, that they sum to ~1.0.
    The decay CURVE is a choice, not a measurement, and harmonic is the mildest
    honest one: it keeps the lead reference loudest without collapsing the tail
    to nothing, which is what an exponential would do by slot four.
    """
    return [1.0 / (i + 1) for i in range(n)]


def _ordinal_prefix(shape: str) -> str:
    """The ``@Image``-style handle this destination uses, read from its shape."""
    match = re.search(r"@([A-Za-z]+)\d", shape)
    return f"@{match.group(1)}" if match else "@Image"


def _snake_handle(shape: str) -> str:
    """The ``image_1``-style handle this destination uses, read from its shape."""
    match = re.search(r"\b([a-z][a-z_]*?)_1\b", shape)
    return match.group(1) if match else "image"


def _emit_ordinal_slots(
    shape: str, destination: Destination | None, rows: list[dict[str, Any]]
) -> tuple[list[str], str]:
    """Slot position IS the handle: ``@Image1`` is the first reference.

    The 1-based handle against the 0-based payload position is the whole
    hazard this preview exists to make visible.
    """
    prefix = _ordinal_prefix(shape)
    labels = [f"{prefix}{row['ordinal']}" for row in rows]
    body = "\n".join(
        f"{label} = {row['url'] or row['local_path'] or '(no source)'}"
        for label, row in zip(labels, rows, strict=True)
    )
    return labels, body


def _emit_url_weight_string(
    shape: str, destination: Destination | None, rows: list[dict[str, Any]]
) -> tuple[list[str], str]:
    """A weighted URL string, in whichever of the two dialects the shape names."""
    dest_key = destination.key if destination else "this destination"
    _require_urls(rows, dest_key)
    weights = _rank_weights(len(rows))

    if _KREA_FIELD in shape:
        # "strengths decaying by rank and summing ~1.0" — normalise, then round
        # to the two decimals an API request would carry. "~1.0" is the shape's
        # own tolerance; rounding is why it is not exactly 1.0.
        total = sum(weights) or 1.0
        strengths = [round(w / total, 2) for w in weights]
        labels = [f"{row['url']}::{s}" for row, s in zip(rows, strengths, strict=True)]
        payload = {
            _KREA_FIELD: [
                {"url": row["url"], "strength": s}
                for row, s in zip(rows, strengths, strict=True)
            ]
        }
        return labels, json.dumps(payload, indent=2)

    flag = re.search(r"--([a-z]+)", shape)
    flag_name = flag.group(1) if flag else "sref"
    # Relative weights against a lead of 100: Midjourney's `::` weight is a
    # ratio between references, so only their proportions carry.
    scaled = [max(1, round(100 * w)) for w in weights]
    labels = [f"{row['url']}::{w}" for row, w in zip(rows, scaled, strict=True)]
    return labels, f"--{flag_name} " + " ".join(labels)


def _emit_uri_object_list(
    shape: str, destination: Destination | None, rows: list[dict[str, Any]]
) -> tuple[list[str], str]:
    """``[{"uri": ...}, ...]`` — the array the Runway adapter already sends.

    The ordinal_label is the ``image_1`` handle the shape says ``promptText``
    must use to address each slot; the array itself carries no names, so the
    handle only means anything if the array order is preserved.
    """
    dest_key = destination.key if destination else "this destination"
    _require_urls(rows, dest_key)
    handle = _snake_handle(shape)
    labels = [f"{handle}_{row['ordinal']}" for row in rows]
    return labels, json.dumps([{"uri": row["url"]} for row in rows], indent=2)


def _emit_ranked_file_bundle(
    shape: str, destination: Destination | None, rows: list[dict[str, Any]]
) -> tuple[list[str], str]:
    """Rank-numbered files in a folder — the universal tier: a person drags them in.

    The order survives as the filename, because a folder drop has no other way
    to carry it: the receiving app sorts by name.
    """
    labels = [_bundle_filename(row) for row in rows]
    lines = [
        f"{label}  <-  {row['url'] or row['local_path'] or '(no source)'}"
        for label, row in zip(labels, rows, strict=True)
    ]
    convention = f"{shape} {getattr(destination, 'naming_convention', '') or ''}".lower()
    if "contact sheet" in convention or "contact_sheet" in convention:
        lines.append("contact_sheet.png")
    if "cheatsheet" in convention:
        lines.append("cheatsheet.txt")
    return labels, "\n".join(lines)


def _multipart_fields(naming_convention: str) -> dict[str, str]:
    """The multipart field names, read out of the destination's own convention."""
    fields = dict(re.findall(r"\b([a-z_]+)=([^,;\s]+)", naming_convention or ""))
    return fields or {"image": "<bytes>"}


def _emit_http_multipart(
    shape: str, destination: Destination | None, rows: list[dict[str, Any]]
) -> tuple[list[str], str]:
    """One POST per file, rank-prefixed so graph order mirrors selection order.

    The endpoint template's ``{host}`` and the convention's ``<board-slug>`` are
    left verbatim: this is a preview, and filling them with a guess would show
    the reader a request that was never going to be sent.
    """
    labels = [_bundle_filename(row) for row in rows]
    endpoint = getattr(destination, "endpoint_template", None) or "http://{host}/upload/image"
    fields = _multipart_fields(getattr(destination, "naming_convention", "") or "")
    lines = []
    for label in labels:
        parts = [
            f"{key}=@{label}" if key == "image" else f"{key}={value}"
            for key, value in fields.items()
        ]
        lines.append(f"POST {endpoint}  " + "  ".join(parts))
    return labels, "\n".join(lines)


def _emit_clipboard_sequence(
    shape: str, destination: Destination | None, rows: list[dict[str, Any]]
) -> tuple[list[str], str]:
    """Refs dealt one at a time; the human performs every in-app action.

    No ordered_refs emission uses this kind yet. It is rendered anyway so that
    adding the row is a data change, not a code change — and so the switch over
    EmissionKind stays total.
    """
    total = len(rows)
    labels = [f"paste {row['ordinal']} of {total}" for row in rows]
    lines = [
        f"{label}: {row['url'] or row['local_path'] or '(no source)'}"
        for label, row in zip(labels, rows, strict=True)
    ]
    return labels, "\n".join(lines)


def _emit_mcp_push(
    shape: str, destination: Destination | None, rows: list[dict[str, Any]]
) -> tuple[list[str], str]:
    """Chained official MCP tool calls, one per reference, in order.

    Unused by ordered_refs today; see :func:`_emit_clipboard_sequence`.
    """
    total = len(rows)
    labels = [f"call {row['ordinal']} of {total}" for row in rows]
    lines = [
        f"{label}: push {row['url'] or row['local_path'] or '(no source)'}"
        for label, row in zip(labels, rows, strict=True)
    ]
    return labels, "\n".join(lines)


def _emit_timeline_otio(
    shape: str, destination: Destination | None, rows: list[dict[str, Any]]
) -> tuple[list[str], str]:
    """An OTIO timeline with a CMX3600 EDL fallback beside the rendered MP4.

    What the NLE imports is written by ``timeline.py`` from an *edit*: one
    video track of source runs and inserted renders, a marker per transition
    (and per cut when asked), non-drop-frame. References never travel as
    clips — they reach the timeline through the renders they steered — so a
    preview over a selection shows the sidecar pair the destination's
    convention names and, in rank order, the references behind it.
    """
    labels = [f"ref {row['ordinal']:02d}" for row in rows]
    lines = [
        "<stem>_setwall.otio  OTIO_SCHEMA Timeline.1: one video track, "
        "markers per transition, non-drop-frame",
        "<stem>_setwall.edl   CMX3600 fallback with LOC marker lines",
    ]
    lines += [
        f"{label}: {row['url'] or row['local_path'] or '(no source)'}"
        for label, row in zip(labels, rows, strict=True)
    ]
    convention = getattr(destination, "naming_convention", "") or ""
    if convention:
        lines.append(f"import: {convention}")
    return labels, "\n".join(lines)


_EMITTERS = {
    EmissionKind.ORDINAL_SLOTS: _emit_ordinal_slots,
    EmissionKind.URL_WEIGHT_STRING: _emit_url_weight_string,
    EmissionKind.URI_OBJECT_LIST: _emit_uri_object_list,
    EmissionKind.RANKED_FILE_BUNDLE: _emit_ranked_file_bundle,
    EmissionKind.HTTP_MULTIPART: _emit_http_multipart,
    EmissionKind.CLIPBOARD_SEQUENCE: _emit_clipboard_sequence,
    EmissionKind.MCP_PUSH: _emit_mcp_push,
    EmissionKind.TIMELINE_OTIO: _emit_timeline_otio,
}

# A kind with no renderer would fail at emit time, on a real selection, for a
# user. Fail at import instead.
_MISSING = set(EmissionKind) - set(_EMITTERS)
if _MISSING:  # pragma: no cover - a guard against a future enum member
    raise RuntimeError(f"EmissionKind(s) with no renderer: {sorted(_MISSING)}")
