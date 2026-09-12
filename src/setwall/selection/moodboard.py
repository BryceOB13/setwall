"""Cross-board moodboards: a deterministic substrate, LLM identity on top.

Began as a hand-made deliverable: three boards tiled into grids and 17 pins
picked into 5 named groups mapped to clips of an edit — pure vision
judgment. Productized with one
constraint: "ideally it's deterministic though... a pattern that would be
fixed."

Pure-deterministic *clustering* is refuted on this exact data — cosine
k-means silhouette measured 0.162-0.264 on the real boards, three of four
below the no-substantial-structure line, and the finding replicated. The
partition is not there, so this module never claims one. What reconciles the
constraint with the measurement:

- **The substrate is a fixed pattern, not a clustering claim.** Medoid
  neighborhoods computed with zero randomness: canonical content-hash
  ordering, a most-central seed, farthest-point medoid selection, hash-order
  tie-breaks. Same images + same embeddings → byte-identical groups, every
  run, forever. These are *neighborhoods* — deliberately never called
  universes, never given stable IDs across re-index.
- **Identity is judgment, and says so.** An LLM pass names each
  neighborhood, prunes misfits, and maps groups to scene labels when a shot
  list is supplied — temperature 0 over the fixed substrate, so re-runs are
  near-stable, and every LLM-derived field is provenance-labeled as judgment
  rather than measurement.
- **The deliverable is pixels.** Groups carry image hashes and URLs, and the
  contact-sheet PNG is the user-facing artifact. Names and captions are
  labels for humans; they are never what reaches a generation model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..exceptions import SetwallError
from .curation import CURATION_MODEL, _encode

logger = logging.getLogger(__name__)

MAX_GROUPS = 12
MIN_GROUPS = 2
JUDGE_IMAGES_PER_GROUP = 9
THUMB_EDGE = 220
SHEET_COLUMNS = 8
LABEL_BAND_PX = 34


@dataclass
class MoodboardGroup:
    """One neighborhood, plus whatever identity the LLM pass gave it."""

    medoid_hash: str
    hashes: list[str]
    name: str | None = None
    caption: str | None = None
    maps_to: list[str] = field(default_factory=list)
    pruned: list[str] = field(default_factory=list)

    def describe(self, urls: dict[str, str | None]) -> dict[str, Any]:
        return {
            "name": self.name or f"group {self.medoid_hash[:8]}",
            "caption": self.caption,
            "maps_to": self.maps_to,
            "pin_hashes": self.hashes,
            "urls": [urls.get(h) for h in self.hashes],
            "pruned_by_judgment": self.pruned,
            "provenance": {
                "membership": "deterministic substrate (fixed medoid pattern, no RNG)",
                "identity": "llm judgment at temperature 0"
                if self.name
                else "unnamed (llm pass skipped or failed)",
            },
        }


def deterministic_groups(
    matrix: np.ndarray, hashes: list[str], n_groups: int
) -> list[MoodboardGroup]:
    """Fixed medoid neighborhoods over an embedding matrix. Zero randomness.

    The pattern, in full, so its determinism is auditable:
    canonical order = content hashes ascending; first medoid = the most
    central image (highest mean cosine to all, hash tie-break); each further
    medoid = the image least similar to its nearest existing medoid
    (farthest-point traversal, hash tie-break); membership = nearest medoid,
    hash tie-break; members ordered by similarity to their medoid.

    Raises:
        SetwallError: If fewer images than groups were supplied.
    """
    if len(hashes) < n_groups:
        raise SetwallError(
            f"Cannot form {n_groups} groups from {len(hashes)} images — index more "
            f"boards or ask for fewer groups."
        )

    order = sorted(range(len(hashes)), key=lambda i: hashes[i])
    canon = [hashes[i] for i in order]
    m = matrix[order].astype(np.float32)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    sims = m @ m.T  # cosine similarity, rows in canonical order

    centrality = sims.mean(axis=1)
    first = int(max(range(len(canon)), key=lambda i: (centrality[i], canon[i])))
    medoids = [first]
    while len(medoids) < n_groups:
        nearest = sims[:, medoids].max(axis=1)
        nxt = int(
            min(
                (i for i in range(len(canon)) if i not in medoids),
                key=lambda i: (nearest[i], canon[i]),
            )
        )
        medoids.append(nxt)

    assigned: dict[int, list[int]] = {mi: [] for mi in medoids}
    for i in range(len(canon)):
        best = max(medoids, key=lambda mi: (sims[i, mi], canon[mi]))
        assigned[best].append(i)

    groups = []
    for mi in medoids:
        members = sorted(assigned[mi], key=lambda i: (-sims[i, mi], canon[i]))
        groups.append(
            MoodboardGroup(medoid_hash=canon[mi], hashes=[canon[i] for i in members])
        )
    groups.sort(key=lambda g: (-len(g.hashes), g.medoid_hash))
    return groups


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _parse_identity(text: str, n_members: int) -> dict[str, Any] | None:
    """Parse one group's identity reply, tolerating fenced or prefixed JSON."""
    match = _JSON_BLOCK.search(text)
    if not match:
        return None
    try:
        body = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(body, dict) or not isinstance(body.get("name"), str):
        return None
    misfits = [
        i for i in body.get("misfits", [])
        if isinstance(i, int) and 0 <= i < n_members
    ]
    maps_to = [s for s in body.get("maps_to", []) if isinstance(s, str)][:8]
    return {
        "name": body["name"].strip()[:60],
        "caption": (body.get("caption") or "").strip()[:300] or None,
        "misfits": misfits,
        "maps_to": maps_to,
    }


async def identify_groups(
    client: Any,
    groups: list[MoodboardGroup],
    paths: dict[str, str],
    scene_map: list[str] | None = None,
    *,
    model: str = CURATION_MODEL,
) -> int:
    """Name each neighborhood, prune misfits, map to scenes. Judgment, labeled.

    One temperature-0 call per group. A failed or unparseable reply leaves
    that group unnamed rather than failing the moodboard — the substrate is
    the product; identity is enrichment.

    Returns:
        Number of LLM calls made (the cost the caller reports).
    """
    calls = 0
    scenes_clause = (
        "Scene/beat labels to map onto (use maps_to, only where a group truly "
        f"serves one): {json.dumps(scene_map)}. "
        if scene_map
        else ""
    )
    for group in groups:
        shown = group.hashes[:JUDGE_IMAGES_PER_GROUP]
        blocks: list[dict[str, Any]] = []
        shown_ok: list[str] = []
        for h in shown:
            enc = _encode(paths[h]) if h in paths else None
            if enc is not None:
                blocks.append(enc)
                shown_ok.append(h)
        if not blocks:
            continue
        prompt = (
            f"These {len(shown_ok)} images were grouped by visual-embedding "
            f"proximity from a creative reference board. Reply with ONLY a JSON "
            f'object: {{"name": "2-4 word group name", "caption": "one sentence '
            f'on what unites them, visually", "misfits": [zero-based indexes of '
            f'images that do NOT belong], "maps_to": [labels]}}. '
            f"{scenes_clause}"
            f"Name what you SEE — palette, architecture, light, subject — not "
            f"what you imagine."
        )
        try:
            resp = await client.messages.create(
                model=model,
                max_tokens=300,
                temperature=0.0,
                messages=[{"role": "user", "content": [*blocks, {"type": "text", "text": prompt}]}],
            )
            calls += 1
            parsed = _parse_identity(
                "".join(b.text for b in resp.content if getattr(b, "type", "") == "text"),
                len(shown_ok),
            )
        except Exception as exc:
            logger.warning("Moodboard identity call failed for a group: %s", str(exc)[:200])
            parsed = None
        if parsed is None:
            continue
        group.name = parsed["name"]
        group.caption = parsed["caption"]
        group.maps_to = parsed["maps_to"]
        pruned_hashes = {shown_ok[i] for i in parsed["misfits"]}
        if pruned_hashes and len(pruned_hashes) < len(group.hashes):
            group.pruned = [h for h in group.hashes if h in pruned_hashes]
            group.hashes = [h for h in group.hashes if h not in pruned_hashes]
    return calls


def render_contact_sheet(
    groups: list[MoodboardGroup], paths: dict[str, str], out_path: Path
) -> Path:
    """The user-facing artifact: one labeled band of thumbnails per group."""
    from PIL import Image, ImageDraw

    cols = SHEET_COLUMNS
    width = cols * THUMB_EDGE
    bands: list[tuple[str, list[Image.Image]]] = []
    for g in groups:
        thumbs = []
        for h in g.hashes:
            p = paths.get(h)
            if not p or not Path(p).is_file():
                continue
            try:
                with Image.open(p) as opened:
                    im = opened.convert("RGB")
                    im.thumbnail((THUMB_EDGE, THUMB_EDGE), Image.Resampling.LANCZOS)
                    thumbs.append(im.copy())
            except OSError:
                continue
        label = g.name or f"group {g.medoid_hash[:8]}"
        if g.maps_to:
            label += "  →  " + ", ".join(g.maps_to)
        bands.append((label, thumbs))

    heights = [
        LABEL_BAND_PX + THUMB_EDGE * max(1, -(-len(t) // cols)) for _, t in bands
    ]
    sheet = Image.new("RGB", (width, max(1, sum(heights))), (16, 16, 18))
    draw = ImageDraw.Draw(sheet)
    y = 0
    for (label, thumbs), band_h in zip(bands, heights, strict=True):
        draw.rectangle([0, y, width, y + LABEL_BAND_PX], fill=(28, 28, 32))
        draw.text((10, y + 9), label, fill=(235, 235, 230))
        for i, im in enumerate(thumbs):
            cx = (i % cols) * THUMB_EDGE + (THUMB_EDGE - im.width) // 2
            cy = y + LABEL_BAND_PX + (i // cols) * THUMB_EDGE + (THUMB_EDGE - im.height) // 2
            sheet.paste(im, (cx, cy))
        y += band_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "PNG")
    return out_path


def moodboard_digest(hashes: list[str], n_groups: int) -> str:
    """Deterministic artifact name: same inputs → same file, forever."""
    basis = json.dumps({"hashes": sorted(hashes), "groups": n_groups})
    return hashlib.sha256(basis.encode()).hexdigest()[:16]
