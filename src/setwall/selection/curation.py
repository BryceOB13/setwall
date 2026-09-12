"""Agentic curation: three vision judges, majority-voted, over a selection.

Shipped on a four-board experiment (2026-08-19, no failure boards). The shape
of the feature *is* the experiment's boundary analysis:

**Three judges, majority vote — not one judge, not unanimity.** On the most
stylistically heterogeneous board one judge misidentified an image outright;
the vote absorbed it. Two of four boards produced *identical* keep-lists from
all three judges (Jaccard 1.0 against a 0.347 chance baseline), which is what
makes an aggregated verdict sellable where a single opinion is noise.

**The unit is the keep/drop verdict.** Pair-level conflict explanations
fragment agreement — the same judgement surfaces as different pairs — so
conflicts ship as advisory colour, never as the charged output.

**What this catches that free arithmetic structurally cannot:** same-role
duplication (dangerous *because* the images are similar, hence invisible to
any most-distant metric), semantic scene contradictions, and text-leak hazards
— a legible sign in a reference imprints on generations, and it reads as an
arithmetic inlier. Measured misfire in the other direction too: arithmetic's
biggest outliers were unanimous keeps on three of three boards, so an
outlier-pruning heuristic would drop the best references and keep the worst.

This costs real money (three vision calls per pass), so it is opt-in
(``curate=True``), never the default — ``select_references`` spending nothing
is settled. It also never *reorders silently*: the verdict comes back beside
the selection, and dropping is the caller's move.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

JUDGE_COUNT = 3

# Haiku handles this: the task is comparative visual judgement over a small set
# with a strict output contract, not open-ended reasoning. Three Haiku passes
# cost roughly what one larger-model pass would, and the experiment's value came
# from the VOTE, not from any single judge's brilliance.
CURATION_MODEL = "claude-haiku-4-5-20251001"

# Judges see downscaled copies. Conflict judgement is about composition, light,
# palette and role — none of which needs full resolution — and every pixel sent
# is billed. 512px keeps a 12-image pack around 1-2k vision tokens per image.
JUDGE_IMAGE_EDGE = 512

_MAJORITY = JUDGE_COUNT // 2 + 1

_JUDGE_PROMPT = """You are judging {n} reference images selected for one \
video-generation scene. The scene: "{scene}"

The images are numbered 1..{n} in the order attached. After looking at ALL of \
them, return STRICT JSON, nothing else:

{{"drops": [{{"index": <1-based>, "reason": "<specific attribute>"}}],
  "conflicts": [{{"a": <index>, "b": <index>, "reason": "<attribute in conflict>"}}],
  "keep_order": [<1-based indexes of the images you would send, best first>]}}

Rules:
- DROP an image only for a nameable defect: it contradicts the scene, it
  duplicates another image's job, it carries legible text or a logo that will
  imprint on the generation, or it is technically unusable.
- CONFLICTS are pairs that should not be sent together (same-role duplication,
  lighting collision, palette collision). Flag only what you are confident of.
- Judge only what you can SEE. Name attributes, never taste words.
- Every index must be between 1 and {n}. JSON only."""


@dataclass(frozen=True, slots=True)
class CurationVerdict:
    """The majority-voted result of one curation pass."""

    keeps: tuple[str, ...]
    drops: tuple[dict[str, Any], ...]
    advisory_conflicts: tuple[dict[str, Any], ...]
    judges_counted: int
    unanimous: bool
    model: str

    def describe(self) -> dict[str, Any]:
        return {
            "keeps": list(self.keeps),
            "drops": list(self.drops),
            "advisory_conflicts": list(self.advisory_conflicts),
            "judges_counted": self.judges_counted,
            "unanimous_drops": self.unanimous,
            "model": self.model,
            "note": (
                "Majority vote of independent vision judges. Drops are the "
                "charged verdict; conflicts are advisory colour. Nothing was "
                "removed from the selection — dropping is the caller's move."
            ),
        }


def _encode(path: str) -> dict[str, Any] | None:
    """One image as an API vision block, downscaled to the judge edge."""
    from PIL import Image

    try:
        with Image.open(path) as opened:
            im = opened.convert("RGB")
            im.thumbnail((JUDGE_IMAGE_EDGE, JUDGE_IMAGE_EDGE), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80)
    except OSError:
        logger.warning("Curation could not read %s; excluded from judging", path)
        return None
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.b64encode(buf.getvalue()).decode("ascii"),
        },
    }


def parse_judge(text: str, n: int) -> dict[str, Any] | None:
    """Parse one judge's reply, tolerating fenced or prefixed JSON.

    Returns ``None`` when the reply is unusable — an unparseable judge is
    excluded from the vote rather than guessed at, and the verdict reports how
    many judges actually counted.
    """
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    def _valid(i: Any) -> bool:
        return isinstance(i, int) and 1 <= i <= n

    drops = [
        d for d in parsed.get("drops", [])
        if isinstance(d, dict) and _valid(d.get("index"))
    ]
    conflicts = [
        c for c in parsed.get("conflicts", [])
        if isinstance(c, dict) and _valid(c.get("a")) and _valid(c.get("b"))
    ]
    return {"drops": drops, "conflicts": conflicts}


def tally(
    judge_results: list[dict[str, Any] | None], hashes: list[str]
) -> CurationVerdict:
    """Majority-vote the judges into one verdict.

    An image is dropped when a majority of *counted* judges dropped it. With
    three judges that is two; if only two parsed, still two — a single judge is
    never enough to charge a verdict on, so with one counted judge everything
    is advisory and nothing is dropped.
    """
    counted = [j for j in judge_results if j is not None]
    n_counted = len(counted)
    threshold = max(_MAJORITY, 2) if n_counted >= 2 else len(hashes) + 1

    votes: dict[int, list[str]] = {}
    for judge in counted:
        for drop in judge["drops"]:
            votes.setdefault(drop["index"], []).append(str(drop.get("reason", "")))

    dropped_idx = {i for i, reasons in votes.items() if len(reasons) >= threshold}
    drops = tuple(
        {
            "content_hash": hashes[i - 1],
            "position": i - 1,
            "votes": len(votes[i]),
            "reasons": votes[i],
        }
        for i in sorted(dropped_idx)
    )
    keeps = tuple(h for i, h in enumerate(hashes, 1) if i not in dropped_idx)

    conflict_votes: dict[tuple[int, int], list[str]] = {}
    for judge in counted:
        for c in judge["conflicts"]:
            key = (min(c["a"], c["b"]), max(c["a"], c["b"]))
            conflict_votes.setdefault(key, []).append(str(c.get("reason", "")))
    advisory = tuple(
        {
            "a": hashes[a - 1],
            "b": hashes[b - 1],
            "votes": len(reasons),
            "reasons": reasons,
        }
        for (a, b), reasons in sorted(
            conflict_votes.items(), key=lambda kv: -len(kv[1])
        )
        if len(reasons) >= 2  # advisory still needs agreement to be worth showing
    )

    unanimous = bool(dropped_idx) and all(
        len(votes[i]) == n_counted for i in dropped_idx
    )
    return CurationVerdict(
        keeps=keeps,
        drops=drops,
        advisory_conflicts=advisory,
        judges_counted=n_counted,
        unanimous=unanimous,
        model=CURATION_MODEL,
    )


async def curate(
    client: Any,
    scene: str,
    hashes: list[str],
    paths: list[str],
    *,
    model: str = CURATION_MODEL,
) -> CurationVerdict:
    """Run the three-judge pass over a served selection.

    Args:
        client: An ``AsyncAnthropic`` — the server's lifespan client.
        scene: The scene the selection was ranked against.
        hashes: Content hashes in served order.
        paths: Local image paths aligned with ``hashes``.

    Returns:
        The majority verdict. Judges that fail (API error, unparseable reply)
        are excluded and reported, never guessed at.
    """
    blocks = [_encode(p) for p in paths]
    usable = [(h, b) for h, b in zip(hashes, blocks, strict=True) if b is not None]
    if len(usable) < 2:
        return CurationVerdict(
            keeps=tuple(hashes), drops=(), advisory_conflicts=(),
            judges_counted=0, unanimous=False, model=model,
        )
    kept_hashes = [h for h, _ in usable]
    content: list[dict[str, Any]] = []
    for i, (_, block) in enumerate(usable, 1):
        content.append({"type": "text", "text": f"Image {i}:"})
        content.append(block)
    content.append({
        "type": "text",
        "text": _JUDGE_PROMPT.format(n=len(usable), scene=scene),
    })

    async def one_judge(seed: int) -> dict[str, Any] | None:
        try:
            reply = await client.messages.create(
                model=model,
                max_tokens=1000,
                # Distinct judges, not one judge three times: temperature keeps
                # the draws independent, which is where the vote's value lives.
                temperature=1.0,
                messages=[{"role": "user", "content": content}],
            )
        except Exception:
            logger.exception("Curation judge %d failed; excluded from vote", seed)
            return None
        text = "".join(b.text for b in reply.content if getattr(b, "type", "") == "text")
        return parse_judge(text, len(usable))

    results = await asyncio.gather(*(one_judge(i) for i in range(JUDGE_COUNT)))
    verdict = tally(list(results), kept_hashes)
    logger.info(
        "Curation: %d/%d judges counted, %d drop(s), %d advisory conflict(s)",
        verdict.judges_counted, JUDGE_COUNT, len(verdict.drops),
        len(verdict.advisory_conflicts),
    )
    return verdict
