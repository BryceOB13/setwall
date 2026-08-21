"""Preflight checks for character consistency, learned from a measured failure.

The failure this module exists to prevent, verbatim from the session that paid
for it: five plates generated as five independent ``text_to_image`` calls, each
conditioned on eleven world/mood references and **zero character references**.
The four figures' wardrobe held perfectly across every plate — it was the one
attribute the prompt described — while skin tone, hair and build were **recast
per plate**, because the model had nothing to be consistent *with*. Cost: ~348
credits of plates and redone shots. The check that would have prevented all of
it costs nothing and runs before any spend.

The correct name for the failure is *recasting*, not drift. Drift is identity
degrading across frames; recasting is N independent draws from the model's
prior. No prompt wording fixes it, because consistency comes from **inputs**,
not from asking nicely — the craft rule is that continuity comes from
repetition of pixels and locked text, never from the model remembering.

Every rule here is a *warning producer*, not a gate, with one exception. The
philosophy matches ``validate_plate``: name every problem at once, with the
remedy, before submission. But recasting is a certainty rather than a risk —
independent calls with no shared character reference cannot be consistent —
so that one blocks by default and the caller must opt out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

# Words whose presence in a prompt implies recurring human subjects. Deliberately
# conservative: a false positive costs the caller one override flag, a false
# negative costs a recast cast and hundreds of credits. Matched on word
# boundaries so "personal" and "meniscus" do not trip it.
_PERSON_WORDS = re.compile(
    r"\b(person|people|man|men|woman|women|boy|girl|kid|child|children|figure|"
    r"figures|dancer|dancers|model|models|couple|friends|crowd|character|"
    r"characters|cast|actor|actors|performer|performers|she|he|they)\b",
    re.IGNORECASE,
)

# The documented drift order: hair moves first, then wardrobe, then build and
# skin. A character block that omits the #1 drift vector invites exactly the
# failure that was measured — hair changed twice across plates whose block
# named only garment colours.
_LOCK_FIELDS = ("hair", "garment", "build", "skin")
_FIELD_HINTS = {
    "hair": r"\bhair\b|\bbraids?\b|\bbald\b|\bbuzz ?cut\b|\bponytail\b",
    "garment": r"\bwear|\bjacket\b|\bcoat\b|\bsuit\b|\bdress\b|\bsweat|\bshirt\b|\bhoodie\b",
    "build": r"\bbuild\b|\btall\b|\bshort\b|\bslender\b|\bstocky\b|\bbroad\b",
    "skin": r"\bskin\b|\bcomplexion\b",
}


class Severity(StrEnum):
    BLOCK = "block"
    WARN = "warn"


@dataclass(frozen=True, slots=True)
class CastFinding:
    """One consistency problem, with the fix stated as an action."""

    rule: str
    severity: Severity
    problem: str
    remedy: str

    def describe(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "severity": self.severity.value,
            "problem": self.problem,
            "remedy": self.remedy,
        }


def prompt_implies_people(prompt: str) -> bool:
    """Whether the prompt asks for human subjects."""
    return bool(_PERSON_WORDS.search(prompt or ""))


def check_cast(
    prompt: str,
    *,
    character_ref_count: int,
    plate_count: int = 1,
    character_block: str | None = None,
    reference_order_roles: list[str] | None = None,
    has_closeup: bool = False,
    closeup_face_ref: bool = False,
    narrowing_enabled: bool = False,
) -> list[CastFinding]:
    """Run the consistency preflight over one planned generation or sequence.

    Args:
        prompt: The scene/plate text about to be sent.
        character_ref_count: How many references in the pack are character
            references — images *of the cast*, not of the world.
        plate_count: How many independent generations this sequence will make.
        character_block: The locked character description, if one exists.
        reference_order_roles: Roles of the reference slots in wire order,
            e.g. ``["character", "character", "world", ...]``. Used to enforce
            that truncation from the tail can never drop identity.
        has_closeup: Whether any planned shot is a close-up.
        closeup_face_ref: Whether a close-range face reference exists for it.
        narrowing_enabled: Whether a capacity/narrowing ladder may truncate this
            request's reference list from the tail. Escalates the ordering rule
            from warn to block, because cast-last plus truncation silently
            reproduces the recasting failure behind a full-looking pack —
            verified live when a kind-classified cap (5 human / 9 object)
            tripped and the ladder cut from the tail.

    Returns:
        Findings, blockers first. Empty means the pack is consistent-by-input.
    """
    findings: list[CastFinding] = []
    implies_people = prompt_implies_people(prompt)

    # Rule 1 — the whole measured failure, caught for free. BLOCKS.
    if implies_people and character_ref_count == 0:
        findings.append(CastFinding(
            rule="cast-refs-required",
            severity=Severity.BLOCK,
            problem=(
                "The prompt asks for people but the reference pack contains zero "
                "character references. The model will invent a cast — and with "
                "more than one plate, a different cast each time. Measured: "
                "wardrobe held (it was described), skin/hair/build recast per "
                "plate (they were not conditioned)."
            ),
            remedy=(
                "Generate or approve one plate, crop each figure out as its own "
                "panel (never the whole plate — some models recreate the sheet "
                "layout), and pass the crops as the first reference slots."
            ),
        ))

    # Rule 2 — independent calls cannot be consistent. A certainty, not a risk,
    # but only worth saying when a cast exists to keep consistent.
    if plate_count > 1 and implies_people and character_ref_count == 0:
        findings.append(CastFinding(
            rule="independent-plates",
            severity=Severity.BLOCK,
            problem=(
                f"{plate_count} plates will be generated as independent calls "
                f"with no shared character reference. That is {plate_count} "
                f"independent castings, not one cast in {plate_count} scenes."
            ),
            remedy=(
                "Generate plate 1 first, harvest its cast as cropped panels, and "
                "condition plates 2..N on those crops plus a byte-identical "
                "locked character block."
            ),
        ))

    # Rule 3 — a lock that omits hair fails at the #1 drift vector.
    if character_block:
        missing = [
            field for field in _LOCK_FIELDS
            if not re.search(_FIELD_HINTS[field], character_block, re.IGNORECASE)
        ]
        if "hair" in missing:
            findings.append(CastFinding(
                rule="lock-block-hair",
                severity=Severity.WARN,
                problem=(
                    "The character block never mentions hair — the documented #1 "
                    "drift vector. Measured: a block naming only garment colours "
                    "held wardrobe perfectly while hair changed twice."
                ),
                remedy=(
                    "State hair length, style and colour in the locked block, and "
                    "restate the block byte-identically in every prompt. Field "
                    "order by drift frequency: hair, garments largest-to-smallest "
                    "with colour adjacent, build, skin."
                ),
            ))
        elif missing:
            findings.append(CastFinding(
                rule="lock-block-fields",
                severity=Severity.WARN,
                problem=f"The character block omits: {', '.join(missing)}.",
                remedy="Describe every field the shots will make visible.",
            ))

    # Rule 4 — truncation from the tail must never be able to drop identity.
    # Interacts with the capacity ladder: when a provider forces a smaller set,
    # the images that go are the last ones, so identity must not live there.
    if reference_order_roles:
        first_world = next(
            (i for i, role in enumerate(reference_order_roles) if role != "character"),
            None,
        )
        last_character = max(
            (i for i, role in enumerate(reference_order_roles) if role == "character"),
            default=None,
        )
        if (
            first_world is not None
            and last_character is not None
            and last_character > first_world
        ):
            findings.append(CastFinding(
                rule="identity-before-world",
                # Standalone this is advice; with a ladder active it is the
                # original recasting failure wearing a full-looking pack —
                # worse than zero refs, because nothing looks wrong.
                severity=Severity.BLOCK if narrowing_enabled else Severity.WARN,
                problem=(
                    f"A character reference sits at slot {last_character} behind a "
                    f"world reference at slot {first_world}. A capacity ladder "
                    f"truncates from the tail, so narrowing can silently drop the "
                    f"cast while keeping scenery."
                    + (" A ladder IS active on this request." if narrowing_enabled else "")
                ),
                remedy="Order every character reference before the first world reference.",
            ))

    # Rule 5 — a wide-shot crop cannot carry a close-up.
    if has_closeup and character_ref_count > 0 and not closeup_face_ref:
        findings.append(CastFinding(
            rule="closeup-needs-face-ref",
            severity=Severity.WARN,
            problem=(
                "A close-up is planned but every character reference derives from "
                "wide shots. A face occupying few pixels in the reference cannot "
                "be read as an identity at close range — the model will invent one."
            ),
            remedy=(
                "Harvest a close-range face panel (crop the face region, or "
                "generate a tighter angle of the approved cast) before the "
                "close-up is generated."
            ),
        ))

    findings.sort(key=lambda f: 0 if f.severity is Severity.BLOCK else 1)
    return findings


def blockers(findings: list[CastFinding]) -> list[CastFinding]:
    """The findings that should stop a submission outright."""
    return [f for f in findings if f.severity is Severity.BLOCK]
