"""What must be known before a shot list may be returned.

Unified from practitioner walkthroughs, template software and tech-scout
checklists (2026-08-19 sweep). The rule the whole module enforces comes from
the tools working crews actually use: **StudioBinder and Shot Lister literally
refuse to create a shot without a scene**, and Shot Lister makes you edit the
lens dropdown to your real package *before* listing so the tool can never
propose glass you don't own. Planning without intake is how a list proposes a
dolly with no grip, a 3m move on a 1m slider, and a sunset anchor nobody
recorded.

Six inputs are mandatory (lenses, cameras, equipment, staff, extras,
location); the sweep validated every one against independent
sources. It also surfaced four the practitioners demand that were not named:

- **time_budget** — the schedule columns are underivable without it (Camp
  budgets 15 to 30min per shot; Storyflow's feasibility rule needs a denominator).
- **deliverables** — 9:16 must be framed *at the shoot*, not in post; aspect is
  locked before the list everywhere it was checked.
- **beats** — the spine every phase inherits from; without them there are no
  rows to plan.
- **reference_board** — every serious template carries a per-row reference
  cell, and without a board this module cannot emit its differentiating column
  (the ordered reference pack) and degrades to what every other shot-list tool
  already does.

Missing REQUIRED fields block planning, all named at once with why each one
changes the plan — the same shape as ``validate_plate`` and ``check_cast``:
every problem in one pass, before anything is spent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .exceptions import SetwallError


@dataclass(frozen=True, slots=True)
class IntakeField:
    """One thing the planner needs to know, and why it changes the plan."""

    name: str
    required: bool
    expects: str
    why: str
    owner_named: bool = False


INTAKE_FIELDS: tuple[IntakeField, ...] = (
    IntakeField(
        "beats", True,
        "ordered list of story beats/scenes",
        "The spine every phase inherits from. Shot-list software refuses to "
        "create a shot without a scene; without beats there are no rows.",
    ),
    IntakeField(
        "location", True,
        "rooms with depth/width metres, INT/EXT, day/night; optionally sun "
        "windows, power, noise threats",
        "Room depth makes framing feasibility arithmetic — a 4m room caps the "
        "35mm at full-body. INT/EXT and day/night read straight into the slug.",
        owner_named=True,
    ),
    IntakeField(
        "cameras", True,
        "bodies with sensor format and count",
        "Sensor height sits inside the framing identity d = f·H/(k·h); no "
        "lens/room feasibility without it. Body count enables multi-cam on "
        "unrepeatable moments.",
        owner_named=True,
    ),
    IntakeField(
        "lenses", True,
        "focal lengths actually owned, in mm",
        "Shot type implies a lens class, and the tool must never propose glass "
        "you don't own — the strongest precedent in working software.",
        owner_named=True,
    ),
    IntakeField(
        "equipment", True,
        "supports owned: tripod/gimbal/slider/jib/drone, with specs (slider "
        "length, gimbal focal ceiling)",
        "The movement vocabulary is constrained by owned support: a gimbal "
        "cannot hold a locked-off frame, a 1m slider cannot deliver a 3m move.",
        owner_named=True,
    ),
    IntakeField(
        "staff", True,
        "crew size and roles",
        "Crew gates moves (a dolly needs a grip) and drives setup-time "
        "estimates. It is an input TO the location scout, not an output.",
        owner_named=True,
    ),
    IntakeField(
        "cast_and_extras", True,
        "cast with availability windows; extras count",
        "Availability reorders the day (actor-free inserts shoot last so cast "
        "wraps). Generatively double-duty: people-count per shot is the "
        "strongest predictor of capability rating and moderation risk.",
        owner_named=True,
    ),
    IntakeField(
        "time_budget", True,
        "shoot hours or day count, plus fixed anchors (sunset, ceremony start)",
        "Practitioner intake REJECTS a plan request without it — schedule "
        "columns are underivable, and feasibility (~18min per setup) needs a "
        "denominator. Generative analog: total attempt/cost budget.",
    ),
    IntakeField(
        "deliverables", True,
        "aspect ratios, target durations, platforms",
        "9:16 must be framed at the shoot, not in post. Aspect is locked "
        "before the shot list in every source checked; generatively it sets "
        "output parameters outright.",
    ),
    IntakeField(
        "reference_board", True,
        "an indexed Setwall board (or reference set)",
        "Every serious template carries a per-row reference cell. Without a "
        "board this module cannot emit its differentiating column — the "
        "ordered reference pack — and degrades to a generic shot-list tool.",
    ),
    # Optional: planning proceeds on defaults, better with them.
    IntakeField(
        "audio_intent", False,
        "per-scene flag: generated audio / post sound / live pickup",
        "Every generated clip is MOS by default. The practitioners' sound "
        "column survives here as intent, not method.",
    ),
    IntakeField(
        "attempt_budget", False,
        "retries per shot, or a global cap",
        "The shooting-ratio analog. Generation retries cost real money, and a "
        "moderation 422 may still bill if GPU time was spent.",
    ),
    IntakeField(
        "must_have_shots", False,
        "shots that survive any schedule collapse",
        "Must-haves float to the top of each scene regardless of size, so the "
        "day can collapse without losing the film.",
    ),
)

_BY_NAME = {f.name: f for f in INTAKE_FIELDS}


@dataclass(slots=True)
class IntakeVerdict:
    """Whether planning may proceed, and everything missing if not."""

    ok: bool
    missing: list[dict[str, str]] = field(default_factory=list)
    defaulted: list[str] = field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "missing_required": self.missing,
            "proceeding_on_defaults": self.defaulted,
        }


def validate_intake(provided: dict[str, Any]) -> IntakeVerdict:
    """Gate planning on the required fields, naming every gap at once.

    Args:
        provided: Field name → value. A value that is None, an empty string,
            an empty list or an empty dict counts as absent — a form full of
            empty boxes is not an intake.

    Returns:
        ``ok=False`` with every missing required field and its *why*, so the
        caller asks the user once rather than field-by-field. Optional fields
        that are absent are listed as defaulted, never as errors.
    """
    def absent(value: Any) -> bool:
        return value is None or value == "" or value == [] or value == {}

    verdict = IntakeVerdict(ok=True)
    for spec in INTAKE_FIELDS:
        if not absent(provided.get(spec.name)):
            continue
        if spec.required:
            verdict.ok = False
            verdict.missing.append({
                "field": spec.name,
                "expects": spec.expects,
                "why": spec.why,
            })
        else:
            verdict.defaulted.append(spec.name)
    return verdict


def require_intake(provided: dict[str, Any]) -> None:
    """Raise with the complete gap list if planning may not proceed.

    Raises:
        SetwallError: Naming every missing required field and what each
            one changes, in one message rather than one per retry.
    """
    verdict = validate_intake(provided)
    if verdict.ok:
        return
    lines = [
        "A shot list needs these before it can be honest about feasibility:"
    ]
    for gap in verdict.missing:
        lines.append(f"  - {gap['field']}: {gap['expects']}. ({gap['why']})")
    raise SetwallError("\n".join(lines))
