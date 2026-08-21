"""The shot list as an artefact: schema, numbering, coverage law, references.

This is the doctrine layer above ``shotplan`` (lens/room/support feasibility)
and ``coverage`` (the measured generative capability table). It encodes three
things a five-shots-for-five-scenes failure proved the system did not know:

**The artefact has a grammar.** Shot ids are ``{scene}{setup_letter}`` where
the letter indexes the *setup* — generatively, one distinct (prompt,
reference_set, camera_spec) — never the take. Letters skip I and O. A leading
letter means an *inserted scene* (``A6`` comes before 6), the opposite of a
trailing setup letter (``6A``). An ``R`` prefix is a regeneration after
assembly. Scene number is the only stable join key; letters are reassigned on
every re-plan.

**Coverage is a matrix, not a vibe.** Every shot must declare which script
lines it covers; every ACTION line must end up covered on screen or carry a
*signed* off-screen decision — the script supervisor's lined script (straight
line = captured, wavy = deliberately off), enforced as validation. A plan with
a silent coverage hole does not ship. This is the exact check that prevents
the measured failure: the script's actions never reaching the screen.

**Directors think in references.** "Shoot the standoff like Leone" is a lookup
from a scene's dramatic function to a named camera grammar, so the table is
data: film, director, sizes, moves, cadence, and the one signature that makes
it that treatment — plus what a generative camera does to it.

Provenance discipline matches ``coverage.py``: every coverage set and rule is
tagged DOCTRINE (citable film texts), CONVENTION (widely taught, not
book-doctrine), SYNTHESIS (reasoned here from doctrine), or MODULE (a fact
about generative models, not about film). Presenting synthesis as doctrine is
the same failure as presenting inference as measurement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .exceptions import SetwallError

# ── numbering ──────────────────────────────────────────────────────────────

# I and O are always skipped — they read as 1 and 0 on a slate.
SETUP_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXY"

_SHOT_ID_RE = re.compile(r"^(R)?([A-Z]*?)(\d+)([A-Z]{1,2})?$")


def setup_letter(index: int) -> str:
    """The letter for the index-th setup of a scene (0-based). Rolls to AA."""
    if index < 0:
        raise SetwallError(f"Setup index must be non-negative, got {index}")
    n = len(SETUP_LETTERS)
    if index < n:
        return SETUP_LETTERS[index]
    index -= n
    return SETUP_LETTERS[index // n] + SETUP_LETTERS[index % n]


def format_shot_id(scene: int, setup_index: int, *, reshoot: bool = False) -> str:
    """``17A``-style id: scene number + setup letter, optional R prefix."""
    return f"{'R' if reshoot else ''}{scene}{setup_letter(setup_index)}"


def parse_shot_id(shot_id: str) -> dict[str, Any]:
    """Split a shot id into its meaningful parts.

    The subtlety worth a parser at all: a LEADING letter is an inserted scene
    (``A6`` = a scene squeezed in before 6) while a TRAILING letter is a setup
    of the scene (``6A``) — opposite meanings of the same character.

    Raises:
        SetwallError: If the id does not parse.
    """
    match = _SHOT_ID_RE.match(shot_id.strip().upper())
    if not match or not match.group(3):
        raise SetwallError(
            f"{shot_id!r} is not a shot id. Expected [R][inserted-scene letters]"
            f"<scene number>[setup letter], e.g. 17A, A6, R17B."
        )
    reshoot, inserted, scene, setup = match.groups()
    return {
        "reshoot": bool(reshoot),
        "inserted_scene_prefix": inserted or None,
        "scene": int(scene),
        "setup_letter": setup or None,
    }


# ── the row ────────────────────────────────────────────────────────────────


class ShotSize(StrEnum):
    ECU = "ECU"
    CU = "CU"
    MCU = "MCU"
    MS = "MS"
    CS = "CS"
    MFS = "MFS"
    FS = "FS"
    WS = "WS"
    EWS = "EWS"


class Audio(StrEnum):
    """MOS is the generative default: every generated clip is silent until
    sound is separately planned. Treatments whose signature IS an audio
    decision (the Godfather train screech, the withheld whisper) live in this
    column, not in a camera field."""

    MOS = "MOS"
    SYNC = "SYNC"
    VO = "VO"
    WILD = "WILD"


class Coverage(StrEnum):
    ON_SCREEN = "on_screen"
    OFF_SCREEN = "off_screen"


@dataclass(frozen=True, slots=True)
class Line:
    """One line of the scene, as the coverage matrix sees it."""

    line_id: str
    kind: str               # ACTION | DIALOGUE | PROP
    text: str
    action_class: str | None = None
    off_screen_signed: bool = False
    """The wavy line: a deliberate, *signed* decision not to film this.
    Off-screen is never a default — an unsigned uncovered line rejects the plan."""


# Script actions no single generated shot may claim to cover directly. From the
# measured capability table (coverage.py): these decompose or fail. MODULE fact.
FAIL_CLASSES = frozenset({
    "hands_manipulating_objects",
    "character_contact",
    "bite",
    "fast_multi_body_action",
})


@dataclass(slots=True)
class Shot:
    """One row of the shot list."""

    scene: int
    setup_index: int
    description: str
    size: ShotSize
    covers: list[tuple[str, Coverage]]
    angle: str = "EYE"
    move: str = "static"
    lens_mm: float | None = None
    cast: list[str] = field(default_factory=list)
    audio: Audio = Audio.MOS
    decomposition_group: str | None = None
    """Shots produced by decomposing one fail-class action share a group id —
    the action-half, the insert, and the reaction jointly cover the line."""

    notes: str = ""

    def __post_init__(self) -> None:
        # A shot with empty covers answers no beat. Rejected at construction,
        # not at validation, so it cannot exist long enough to look planned.
        if not self.covers:
            raise SetwallError(
                f"Shot {self.shot_id} ({self.description[:40]!r}) declares no "
                f"covers. Every shot must name the script lines it answers."
            )

    @property
    def shot_id(self) -> str:
        return format_shot_id(self.scene, self.setup_index)

    def describe(self) -> dict[str, Any]:
        return {
            "shot_id": self.shot_id,
            "description": self.description,
            "size": self.size.value,
            "angle": self.angle,
            "move": self.move,
            "lens_mm": self.lens_mm,
            "cast": list(self.cast),
            "audio": self.audio.value,
            "covers": [(line, cover.value) for line, cover in self.covers],
            "decomposition_group": self.decomposition_group,
            "notes": self.notes,
        }


# ── the lined-script rule ──────────────────────────────────────────────────


@dataclass(slots=True)
class PlanVerdict:
    """Whether a scene's shot plan is allowed to ship."""

    ok: bool
    uncovered_lines: list[str] = field(default_factory=list)
    unsafe_fail_class: list[str] = field(default_factory=list)
    off_screen_decisions: list[str] = field(default_factory=list)
    thin_coverage: list[str] = field(default_factory=list)
    missing_wrap: list[str] = field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "uncovered_lines": self.uncovered_lines,
            "fail_class_covered_by_single_shot": self.unsafe_fail_class,
            "signed_off_screen": self.off_screen_decisions,
            "thin_coverage_warnings": self.thin_coverage,
            "missing_wrap": self.missing_wrap,
        }


def validate_plan(lines: list[Line], shots: list[Shot]) -> PlanVerdict:
    """The lined-script check: no plan ships with a silent coverage hole.

    Industry provenance: the script supervisor's lined script — a straight
    line through covered material, a wavy line through material deliberately
    left off screen. Encoded as a matrix over (line, shot):

    - Every ACTION/PROP line must be covered on screen by some shot, OR carry
      a *signed* off-screen decision. An unsigned uncovered line **rejects the
      plan and is named** — this is the exact check that prevents the measured
      five-shots-for-five-scenes failure.
    - A fail-class action may never be covered by a single ordinary shot: it
      needs a decomposition group of two or more shots, or the signed wave.
      A single shot claiming it would *look* planned and fail at the model.
    - Dialogue lines with fewer than two covering shots warn (one cut option
      is an edit with no choices).
    - Wrap check per scene: a master-style wide and at least one insert or
      cutaway, because the gap only surfaces in the edit, when regenerating
      matching material may be impossible.
    """
    on_screen: dict[str, list[Shot]] = {}
    for shot in shots:
        for line_id, coverage in shot.covers:
            if coverage is Coverage.ON_SCREEN:
                on_screen.setdefault(line_id, []).append(shot)

    verdict = PlanVerdict(ok=True)

    for line in lines:
        covering = on_screen.get(line.line_id, [])
        if not covering:
            if line.off_screen_signed:
                verdict.off_screen_decisions.append(line.line_id)
            else:
                verdict.ok = False
                verdict.uncovered_lines.append(line.line_id)
            continue

        if line.action_class in FAIL_CLASSES:
            groups = {s.decomposition_group for s in covering}
            grouped = any(
                g is not None
                and sum(1 for s in shots if s.decomposition_group == g) >= 2
                for g in groups
            )
            if not grouped:
                verdict.ok = False
                verdict.unsafe_fail_class.append(line.line_id)

        if line.kind == "DIALOGUE" and len(covering) < 2:
            verdict.thin_coverage.append(line.line_id)

    sizes = {s.size for s in shots}
    if not sizes & {ShotSize.WS, ShotSize.EWS, ShotSize.FS}:
        verdict.missing_wrap.append("no master/wide")
    has_insert = any(
        s.size in (ShotSize.ECU, ShotSize.CU) and not s.cast for s in shots
    )
    if not has_insert:
        verdict.missing_wrap.append(
            "no insert/cutaway — the gap only surfaces in the edit, when "
            "regenerating matching material may be impossible"
        )
    if verdict.missing_wrap:
        verdict.ok = False
    return verdict


def decompose_interaction(
    scene: int, next_setup: int, line: Line, subject: str, counterpart: str
) -> list[Shot]:
    """The Kuleshov operator: cover contact without ever framing it.

    ``INTERACTION(A, B) → action-half + insert + reaction``: no emitted shot
    contains both parties mid-contact; the cut performs the action. This is how
    bites, grabs and hand-work get covered by a stack whose measured fail class
    is exactly those frames.
    """
    group = f"decomp-{scene}-{line.line_id}"
    return [
        Shot(
            scene=scene, setup_index=next_setup,
            description=f"{subject} — the wind-up: {line.text[:50]}, cut before contact",
            size=ShotSize.MS, covers=[(line.line_id, Coverage.ON_SCREEN)],
            cast=[subject], decomposition_group=group,
            notes="action-half; no contact in frame",
        ),
        Shot(
            scene=scene, setup_index=next_setup + 1,
            description=f"insert — the object/effect of: {line.text[:50]}, no hands in frame",
            size=ShotSize.ECU, covers=[(line.line_id, Coverage.ON_SCREEN)],
            decomposition_group=group,
            notes="insert; the most reliable generative class",
        ),
        Shot(
            scene=scene, setup_index=next_setup + 2,
            description=f"{counterpart} — reaction",
            size=ShotSize.CU, covers=[(line.line_id, Coverage.ON_SCREEN)],
            cast=[counterpart], decomposition_group=group,
            notes="reaction; the cut performs the action",
        ),
    ]


# ── film-reference grounding ───────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Treatment:
    """One named way to shoot a scene function, as directors actually cite it."""

    function: str
    film: str
    director: str
    sizes: str
    moves: str
    cadence: str
    signature: str
    generative: str

    def describe(self) -> dict[str, Any]:
        return {
            "function": self.function, "film": self.film, "director": self.director,
            "grammar": {"sizes": self.sizes, "moves": self.moves, "cadence": self.cadence},
            "signature": self.signature, "generative": self.generative,
        }


TREATMENTS: tuple[Treatment, ...] = (
    Treatment(
        "standoff", "The Good, the Bad and the Ugly (1966)", "Sergio Leone",
        "EWS → MS → CU faces → ECU eyes, + inserts of hands/holsters",
        "static only",
        (
            "descending-size ladder in tightening cycles, cut rate accelerating; violence resolved "
            "fast"
        ),
        "Tension carried entirely by size escalation and cut cadence — zero camera movement.",
        "RELIABLE — static faces and object inserts are the measured safe classes.",
    ),
    Treatment(
        "entrance_status", "Goodfellas — Copacabana (1990)", "Martin Scorsese",
        "MS follow", "one continuous Steadicam follow through ≥3 connected spaces (~3min)",
        "no cuts; terminate on the status payoff",
        "The uncut duration IS the status statement — access without friction.",
        "DECOMPOSE into chained single-move follow segments with hidden-cut seams.",
    ),
    Treatment(
        "meal_tension", "The Godfather — Louis restaurant (1972)", "Francis Ford Coppola",
        (
            "one high WS for geography; OTS pair foundation; MCU punctuation; slow push-in on the "
            "decision-maker"
        ),
        "static + one slow push-in",
        "steady 2 to 4s cuts, then a deliberately WITHHELD cut (>10s hold) at the decision beat",
        "The withheld cut at the decision point; a diegetic sound spike substitutes for score.",
        "RELIABLE if faces are locked; the sound spike is an Audio-column decision.",
    ),
    Treatment(
        "first_meeting", "Romeo + Juliet — fish tank (1996)", "Baz Luhrmann",
        "ECU eye through occluding foreground → CU/CU ping-pong → two-shot via reflection",
        "static / slow drift",
        "alternating CUs trading looks, zero dialogue, needle-drop at first eye contact",
        "Eyes first, a transparent barrier between, music replacing speech.",
        "RELIABLE — no contact, no dialogue sync.",
    ),
    Treatment(
        "adversarial_meeting", "Heat — diner (1995)", "Michael Mann",
        "matched OTS/singles, identical size both sides", "static",
        "long ASL, strict alternation; the neutral master abandoned in the edit",
        "Size parity = moral parity; every cut back to the master loses the duel.",
        "RELIABLE with locked identities; lip-sync dialogue is the limiter.",
    ),
    Treatment(
        "interrogation", "The Silence of the Lambs (1991)", "Jonathan Demme",
        "OTS medium-wide ↔ straight-to-lens CU ↔ ECU, as a state machine",
        "static; eyeline directly into lens at peak intensity",
        "transitions fire only on power-shift beats",
        "Proximity ladder mapped to power; direct-address eyeline seats the audience in the chair.",
        "RELIABLE if face identity is locked.",
    ),
    Treatment(
        "chase_vehicle", "The French Connection (1971)", "William Friedkin",
        "forward-travel POV WS; driver CU; obstacle inserts",
        "low front-bumper mount, lens near the ground",
        "POV → reaction → obstacle-insert loop",
        "Low lens height on forward travel reads as speed.",
        "RELIABLE — forward-travel single-move POV is a measured landing class.",
    ),
    Treatment(
        "fast_action_run", "Mad Max: Fury Road (2015)", "George Miller",
        "any size", "any move",
        "ASL ~2s across ~2700 shots; subject dead-centre in EVERY shot of the run",
        "Centre-framing licenses sub-2.5s cutting without disorientation.",
        "PORTABLE RULE: if planned ASL < 2.5s, centre-framed subject is mandatory per shot — "
        "eye-trace across independently generated clips is otherwise uncontrolled.",
    ),
    Treatment(
        "fight", "John Wick (2014) vs The Bourne Supremacy (2004)",
        "Chad Stahelski vs Paul Greengrass",
        "WICK: wide lenses, full-body framing. BOURNE: close handheld",
        "WICK: long Steadicam takes. BOURNE: sub-second cuts",
        "legibility poles: choreography fully visible vs impact over legibility",
        "A legibility enum on any fight treatment.",
        "INVERTED: the legible Wick pole is the measured fail class; Bourne-style close chaos "
        "is feasible because it hides model artifacts exactly as it hid stunt doubles.",
    ),
    Treatment(
        "heist_procedure", "Rififi (1955)", "Jules Dassin",
        "ECU hands+tool inserts ↔ MS worker ↔ WS geography, alternating", "static",
        "cut on process-step boundaries; no dialogue, no music, diegetic labour sound only",
        "Silence plus a procedural insert chain.",
        "SUBSTITUTE — hands+tool ECUs are the fail class; use tool-only inserts (no hands) "
        "plus result-of-action cutaways.",
    ),
    Treatment(
        "montage_ritual", "Requiem for a Dream (2000)", "Darren Aronofsky",
        "static ECU object inserts only", "none",
        "~0.5s per shot, one hard SFX per cut, identical shot order on every recurrence",
        "The identical percussive insert chain marks ritual repetition.",
        "MAXIMALLY RELIABLE — static object ECUs with no hands, the safest class measured.",
    ),
    Treatment(
        "montage_training", "Rocky (1976)", "John G. Avildsen",
        "one repeated motif, faces distant/profiled, terminal landmark wide",
        "simple single-move units", "3 to 6s per shot, music-driven, escalating geography",
        "A repeated physical motif with visible progression; ascent mirrors narrative.",
        "RELIABLE.",
    ),
    Treatment(
        "reveal", "Jaws / Close Encounters — 'the Spielberg Face'", "Steven Spielberg",
        "CU face → object wide", "single push/track in on the face",
        "hold on wordless awe staring off-screen, THEN cut to the object",
        "Reaction BEFORE reveal — the withheld object makes the audience co-experience awe.",
        "RELIABLE — a single push-in on a face is a measured landing class.",
    ),
    Treatment(
        "walk_and_talk", "The West Wing (1999 onward)", "Thomas Schlamme",
        "MS two-shot, waist-up", "operator tracking backwards ahead of the characters",
        "unbroken through contiguous corridors; speaker handoffs at turns",
        "Kinetic urgency injected into pure dialogue; geography revealed free.",
        "DECOMPOSE — lip-sync dialogue is the limiter, not the camera move.",
    ),
    Treatment(
        "party_immersion", "Lovers Rock (Small Axe, 2020)", "Steve McQueen",
        "MS/MCU among bodies; no wides, no coverage structure", "handheld long holds",
        "hold duration scales with the music's energy",
        "The camera is a guest at the party, not an observer of it.",
        (
            "HARD — close frontal faces in crowd contact; decompose along the Boogie Nights oner "
            "instead."
        ),
    ),
    Treatment(
        "goodbye", "The Third Man (1949)", "Carol Reed",
        "one static EWS", "none",
        "a single hold >60s; the subject walks the full depth of frame; no cutaway granted",
        (
            "Force comes from contrast with the film's ~5s ASL; denying the reaction shot is the "
            "statement."
        ),
        "THE MOST RELIABLE GENERATIVE SHOT CLASS — static extreme wide, tiny figure, long hold.",
    ),
)

_TREATMENTS_BY_FUNCTION: dict[str, list[Treatment]] = {}
for _t in TREATMENTS:
    _TREATMENTS_BY_FUNCTION.setdefault(_t.function, []).append(_t)


def treatments_for(function: str) -> list[Treatment]:
    """Named ways to shoot this scene function, or empty if we hold none."""
    return list(_TREATMENTS_BY_FUNCTION.get(function, []))


def functions() -> list[str]:
    """Every scene function the reference table can answer."""
    return sorted(_TREATMENTS_BY_FUNCTION)
