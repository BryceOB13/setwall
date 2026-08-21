"""What a generative camera can actually shoot, as measured data.

This module is the *generative-bias layer* of the shot planner: the capability
table that decides which rows a coverage plan is allowed to contain. It exists
because of a measured failure — a five-scene script covered by five shots, with
the script's actions never filmed — and its content comes from a 42-attempt
live session (28 succeeded, 25 shots delivered across seven models).

**Provenance is structural here, not a comment.** Every rating carries
``measured`` and ``n``. Some rows are inferred: the shot kinds the operating
session *designed around on instinct* and never attempted. Those ship with
``measured=False, n=0`` and render with the word INFERRED, because encoding a
practitioner's avoidance behaviour as if it were measurement is the exact
failure a capability table exists to prevent. They are still worth shipping —
an instinct that fired five times is a hypothesis worth warning on — but a
warning and a datum are different things.

**The inversion is the point.** A coverage planner ported straight from
live-action doctrine will confidently produce a shot list this stack cannot
shoot, because the cost structure is inverted at both ends:

- Shots a DP deprioritises are free and reliable here: object inserts (shot
  last on set, dropped when the day runs long — here the most reliable row in
  the table), empty-location wides (no cast means no identity and no
  moderation), extreme wides with tiny figures (identity cannot drift at a
  scale where it cannot be resolved), and reverse angles (a reverse is just
  another plate at identical cost).
- Coverage that is trivial on set is decompose-or-fail here: a two-hander
  conversation, a simple hand action, an actor crossing to another actor.

So a generative shot list OVER-orders inserts and wides — they are what makes
a cut feel shot rather than generated — and decomposes contact and manipulation
into the edit.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class ShotRating(StrEnum):
    SAFE = "safe"
    RISKY = "risky"
    CONDITIONAL = "conditional"
    DECOMPOSE = "decompose"


@dataclass(frozen=True, slots=True)
class ShotCapability:
    """One shot kind, and what the stack can do with it."""

    kind: str
    rating: ShotRating
    measured: bool
    n: int
    models: tuple[str, ...] = ()
    decomposition: str | None = None
    condition: str | None = None
    notes: str = ""
    corpus: bool = False
    """Corroborated by the 209-tutorial failure corpus (a distillation of
    practitioner reports, not our measurement). A third provenance tier between
    measured and inferred: free evidence someone else paid for. It upgrades an
    inferred row's confidence without ever counting as our n."""

    def describe(self) -> dict[str, Any]:
        if self.measured:
            evidence = f"measured, n={self.n}"
        elif self.corpus:
            evidence = (
                f"CORPUS-CORROBORATED (209-tutorial practitioner distillation), "
                f"n={self.n} live — not our measurement"
            )
        else:
            evidence = f"INFERRED, n={self.n} — never attempted, designed around"
        return {
            "kind": self.kind,
            "rating": self.rating.value,
            "evidence": evidence,
            "models": list(self.models),
            "decomposition": self.decomposition,
            "condition": self.condition,
            "notes": self.notes,
        }


# The rubric, verbatim from the operating session of 2026-08-19 (42 attempts,
# 28 succeeded, 7 models). Measured rows first, in reliability order.
CAPABILITIES: tuple[ShotCapability, ...] = (
    ShotCapability(
        kind="static_wide_no_people",
        rating=ShotRating.SAFE, measured=True, n=4,
        models=("fal/vidu_q2_ref2v", "fal/seedance_2_5_ref2v", "runway/hailuo3"),
        notes=(
            "Zero moderation surface, zero identity drift, motion carried by "
            "water/paper/petals. Landed first take every time — the single most "
            "reliable row in the table."
        ),
    ),
    ShotCapability(
        kind="wide_subject_from_behind_static_or_walking",
        rating=ShotRating.SAFE, measured=True, n=6,
        models=("fal/veo3_i2v", "runway/hailuo3"),
        notes=(
            "No face means no identity drift and no re-roll pressure. Backs "
            "turned leaves skin/hair/build as the only drift channels, and "
            "those are lockable by description."
        ),
    ),
    ShotCapability(
        kind="single_camera_move_named_endpoint",
        rating=ShotRating.SAFE, measured=True, n=9,
        models=("runway/hailuo3", "fal/veo3_i2v", "fal/vidu_q2_ref2v",
                "fal/seedance_2_5_ref2v"),
        condition=(
            "MODEL-DEPENDENT: safe only on models that execute a prompted move. "
            "Measured NOT executing (same plate, byte-identical prompt, n=1 "
            "each): fal/kling_v25_turbo, fal/wan_i2v, fal/hailuo_minimax — they "
            "animate a still. Endpoint anchored to a landmark, never a "
            "direction word."
        ),
        notes="The bread-and-butter shot, on the right models.",
    ),
    ShotCapability(
        kind="extreme_closeup_face_no_camera_move",
        rating=ShotRating.SAFE, measured=True, n=1,
        models=("fal/kling_v25_turbo",),
        notes=(
            "n=1 — provisional. Works because detail density and framing "
            "AGREE: a shot that is already a close-up can spend every word on "
            "skin and sweat without collapsing the frame."
        ),
    ),
    ShotCapability(
        kind="medium_closeup_face_with_camera_move",
        rating=ShotRating.RISKY, measured=True, n=2,
        models=("fal/veo3_i2v",),
        notes=(
            "Both landed but wardrobe drifted on both — a floor-length coat "
            "became a short jacket, a standing figure came back kneeling. Move "
            "plus face is where garment and pose drift live."
        ),
    ),
    ShotCapability(
        kind="crowd_scene_conditioned_on_references",
        rating=ShotRating.CONDITIONAL, measured=True, n=5,
        models=("fal/seedance_2_5_ref2v",),
        decomposition="use a profile that accepts people in its inputs rather than decomposing",
        condition=(
            "The discriminator is NOT crowd-ness and NOT prompt text — both "
            "passing shots described crowds explicitly. It is whether the "
            "REFERENCE IMAGES contain visible faces (2 passed with architecture "
            "pins, 3 refused with face-bearing plates, including our own "
            "generated image at n=1 ref). This is the forbids_faces predicate."
        ),
    ),
    ShotCapability(
        kind="long_take_15s_plus",
        rating=ShotRating.CONDITIONAL, measured=True, n=3,
        models=("fal/seedance_2_5_ref2v", "runway/hailuo3"),
        decomposition="shorten to 8s on veo3 and lose the hold, or use hailuo3",
        condition=(
            "Duration was never the blocker; content was (2 of 3 declined on "
            "content policy). The remaining fallback profile caps at 8s."
        ),
    ),
    # ── Inferred rows. n=0. Warnings, not data. ──────────────────────────
    ShotCapability(
        kind="insert_object_manipulation_hands",
        rating=ShotRating.DECOMPOSE, measured=False, n=0,
        decomposition=(
            "frame the reach and cut before contact; shoot the after-state as "
            "its own insert; let the cut perform the action"
        ),
        corpus=True,
        notes=(
            "Never attempted live (designed around 5+ times). Sourced sweep "
            "2026-08-19 (~15 sources, tiers A-C): the failure has MIGRATED — "
            "finger anatomy largely passes on 2026 flagships (VBench-2.0 ~87%) "
            "while OBJECT-STATE incoherence remains (boxes spawning boxes, food "
            "not depleting; Physics-IQ best model 29.5/100, 'cutting a "
            "tangerine' a named failing scenario — arxiv.org/abs/2501.09038; "
            "Kling's own i2v guide calls complex physical movement "
            "challenging). The split that matters: single familiar continuous "
            "action (eating, rigid grip) passes on flagships per posted "
            "outputs; MULTI-STEP manipulation (pour, type, write) has zero "
            "2026 counter-evidence and stays failing. DECOMPOSE stays the "
            "default; the single-action carve-out is a hypothesis gated on a "
            "paid test — the 2026 passes are on other surfaces or vendor "
            "demos, none on this repo's routes."
        ),
    ),
    ShotCapability(
        kind="multi_character_contact_or_interaction",
        rating=ShotRating.DECOMPOSE, measured=False, n=0,
        decomposition="single-subject shots cut together; the tension is made in the edit",
        corpus=True,
        notes=(
            "Untested live. Corpus, HIGH confidence: contact produces fused "
            "limbs and blended faces — conditioning is built around one "
            "identity anchor and contact is thinly represented in training. "
            "The corpus prescribes exactly this decomposition: shoot coverage "
            "not masters, start a beat AFTER the handshake, cut on the "
            "contact. Two characters is the practical ceiling; 4+ contact is "
            "listed as a class nobody solves — composite it. Sourced 2026: "
            "VBench-2.0's Human Interaction dimension is literally this row "
            "('one person hands an object to another') and SOTA passes only "
            "59-73% (arxiv.org/abs/2503.21755); Hailuo's own docs put "
            "hugs/handshakes 'outside the high-probability envelope'. "
            "Mechanism prior worth testing: limbs-STACKED contact (hug, carry) "
            "sometimes holds, limbs-INTERLEAVED (grappling) breaks."
        ),
    ),
    ShotCapability(
        kind="match_cut_identical_frame",
        rating=ShotRating.DECOMPOSE, measured=False, n=0,
        decomposition=(
            "reuse the SAME plate and change one element; never re-prompt for "
            "a matching frame"
        ),
        corpus=True,
        notes=(
            "VENDOR-CONFIRMED 2026: Google ('seed... doesn't guarantee "
            "determinism'), Vidu and Runway all disclaim it; Kling and MiniMax "
            "expose no seed at all, and fal's kling v2.5-turbo route was "
            "verified live (2026-08-19) to carry no seed param. Plate reuse is "
            "the only route — and even it is not pixel-identical: VAE "
            "round-trip colour drift compounds (~6 usable chained hops). "
            "Refined decomposition: extract the plate ~0.5s before clip end, "
            "trim the first 1-2 join frames, colour-match in post."
        ),
    ),
    # ── Corpus rows: failure classes the live session never touched, from the
    # 209-tutorial distillation. Free evidence someone else paid for. ────────
    ShotCapability(
        kind="mirror_or_reflective_surface",
        rating=ShotRating.DECOMPOSE, measured=False, n=0, corpus=True,
        decomposition=(
            "reframe to a direct angle, or use shallow reflections the audience "
            "cannot audit (wet asphalt, glass tabletop); full mirrors are a VFX "
            "composite, not a generation"
        ),
        notes="Reflections need a scene model the generator does not have.",
    ),
    ShotCapability(
        kind="text_on_moving_surface",
        rating=ShotRating.DECOMPOSE, measured=False, n=0, corpus=True,
        decomposition=(
            "bake text into the still, then 'locked camera, no movement' so the "
            "video model only preserves it; never put text on a rotating surface"
        ),
        notes=(
            "A still needs the word once; a clip needs it on every frame under "
            "changing light. Embedded MOVING text is listed as a class nobody "
            "solves."
        ),
    ),
    ShotCapability(
        kind="physics_event_liquid_glass_impact",
        rating=ShotRating.RISKY, measured=False, n=0, corpus=True,
        decomposition=(
            "one physical event per clip; describe the mechanics literally, not "
            "the event name; composite hero fire/water/smoke from stock plates"
        ),
        notes=(
            "No simulation layer — vendors themselves document causal and "
            "object-permanence failures. Two interacting systems in one clip "
            "is a re-roll factory."
        ),
    ),
    ShotCapability(
        kind="fast_motion_any_subject",
        rating=ShotRating.DECOMPOSE, measured=False, n=0, corpus=True,
        decomposition=(
            "downshift the verb, generate slow and speed up 2x in post; shoot "
            "the wind-up and the reaction and cut over the impact, sell it with "
            "sound"
        ),
        notes=(
            "Deformation scales with motion magnitude on every model tested — "
            "an explicit trade-off, not a bug to prompt away. Restage rather "
            "than change model: model choice is a secondary factor here."
        ),
    ),
    ShotCapability(
        kind="crowd_background_detail",
        rating=ShotRating.RISKY, measured=False, n=0, corpus=True,
        decomposition=(
            "layer foreground/midground/background; haze and defocus the back; "
            "vary angles between shots so broken extras are never scrutinised "
            "twice"
        ),
        notes=(
            "Extras receive near-zero identity budget: lockstep walking, "
            "melting faces. Distinct from crowd-as-single-mass wides, which "
            "are safe."
        ),
    ),
    ShotCapability(
        kind="subject_rotation_or_offscreen_reentry",
        rating=ShotRating.DECOMPOSE, measured=False, n=0, corpus=True,
        decomposition=(
            "cut before the turn-away; re-establish with a fresh "
            "reference-conditioned shot; never let a face leave and re-enter "
            "the frame within one clip"
        ),
        notes=(
            "Vendor self-admission with engineered A/B clips (Hailuo): a "
            "spinning head close-up 'will melt today, full stop', and a face "
            "that exits and re-enters 'comes back as a cousin'. Mechanism: no "
            "persistent object inventory — the scene is rebuilt per frame "
            "(MemoBench, arxiv.org/abs/2606.27537). A distinct axis from fast "
            "motion: re-entry fails even at slow speeds."
        ),
    ),
    ShotCapability(
        kind="action_that_fails_or_visible_cause_effect",
        rating=ShotRating.RISKY, measured=False, n=0, corpus=True,
        decomposition=(
            "show the attempt and the aftermath as separate shots; the miss "
            "happens in the cut, like contact does"
        ),
        notes=(
            "SUCCESS BIAS, documented by Runway's own Gen-4.5 limitations: a "
            "thrown ball always makes the basket, a plant always grows — and "
            "effects can precede causes. A script beat where something FAILS "
            "on screen fights the model's prior."
        ),
    ),
    ShotCapability(
        kind="continuous_dialogue_take_over_10s",
        rating=ShotRating.DECOMPOSE, measured=False, n=0, corpus=True,
        decomposition=(
            "cut on the sync budget: no continuous talking take past ~8-10s, "
            "then a reaction or insert — this is why AI dialogue scenes are "
            "shot-reverse-shot heavy"
        ),
        notes=(
            "Mouth-timing error accumulates; sync collapses past ~70-80 "
            "degrees of head rotation. Keep talking heads near frontal."
        ),
    ),
)

_BY_KIND = {c.kind: c for c in CAPABILITIES}


# Shot kinds a live-action DP deprioritises that are cheap and reliable here.
# A generative shot list should OVER-order these; they are what makes a cut
# feel shot rather than generated.
OVER_ORDER: tuple[tuple[str, str], ...] = (
    ("object_inserts",
     "A DP shoots these last and drops them when the day runs long; here they "
     "are the most reliable and cheapest row. Order more than a live list would."),
    ("empty_location_wides",
     "Removing the cast removes the two hardest problems — identity and "
     "moderation — at identical plate cost."),
    ("extreme_wides_tiny_figures",
     "The safest way to include people at all: identity cannot drift at a "
     "scale where it cannot be resolved."),
    ("reverse_angles",
     "On set a reverse means relighting and resetting; here it is another "
     "plate at identical cost. 'Shoot the reverse even if you won't use it' "
     "is strictly cheaper advice here."),
)

# The inversion running the other way: trivial on set, decompose-or-fail here.
# A coverage planner ported straight from live-action doctrine will confidently
# produce a shot list this stack cannot shoot.
LIVE_CHEAP_GENERATIVE_HARD: tuple[str, ...] = (
    "two-hander conversation in one frame",
    "a simple hand action (grasp, bite, pour)",
    "an actor crossing to another actor",
)


def rate(kind: str) -> ShotCapability | None:
    """The capability row for a shot kind, or None if unrated."""
    return _BY_KIND.get(kind)


def measured_only() -> tuple[ShotCapability, ...]:
    """Rows backed by live generations — the ones safe to present as fact."""
    return tuple(c for c in CAPABILITIES if c.measured)


def warnings_for(kinds: list[str]) -> list[dict[str, Any]]:
    """Everything a coverage plan containing these kinds should hear.

    Unrated kinds produce a caution rather than silence: the table's absence of
    evidence is itself information the planner should surface.
    """
    out: list[dict[str, Any]] = []
    for kind in kinds:
        row = _BY_KIND.get(kind)
        if row is None:
            out.append({
                "kind": kind,
                "rating": "unrated",
                "note": "No capability row for this shot kind — no live evidence either way.",
            })
        elif row.rating in (ShotRating.RISKY, ShotRating.CONDITIONAL, ShotRating.DECOMPOSE):
            out.append(row.describe())
    return out
