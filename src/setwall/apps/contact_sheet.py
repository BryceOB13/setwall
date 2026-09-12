"""The contact sheet — the surface that shows a human the pixels we picked.

Setwall's whole claim is that it moves pixels instead of describing them, and
until this module existed the product could *state* a selection but never
*show* one. ``render_contact_sheet`` takes the exact payload
``select_references`` returns and renders the film-production artefact the
brand is built on: frames in slot order, each stamped with its slot number and
carrying the ranker's own sentence, with the lead frame circled in grease
pencil.

Three constraints that are decisions, not details:

- **Order is the argument, so the sheet argues it.** Slot 1 is drawn larger,
  bordered in ink and circled, because models address references positionally
  and weight the early slots hardest. A grid that treated every frame equally
  would contradict the product it is showing.
- **``local_path`` never reaches a ``src`` attribute.** A filesystem path in an
  ``<img>`` is a broken image everywhere except the machine that wrote it, and
  on a hosted server it publishes the shape of a disk. References without a
  public http(s) URL get a labelled placeholder frame — an honest empty slot
  beats a broken one.
- **Self-contained, no local asset dependency.** The sheet travels: into a
  browser, an email, a client review. So the grease-pencil mark is drawn as
  inline SVG and the sheet loads no file from the repository.

Board names never appear here. Neither does the phrase "call sheet".
"""

from __future__ import annotations

import hashlib
import json
from html import escape
from typing import Any
from urllib.parse import urlsplit

from ..exceptions import SetwallError

__all__ = [
    "DROPPED_CLASS",
    "LEAD_CLASS",
    "default_filename",
    "render_contact_sheet",
    "slate_line",
]

LEAD_CLASS = "frame--lead"
"""Class on the slot-1 figure. Named as a constant so callers and tests agree."""

DROPPED_CLASS = "frame--dropped"
"""Class on a frame the curation judges voted to drop. Advisory: nothing is removed."""

SLATE_MARK = "MADE WITH SETWALL"
"""Public-surface slate suffix. Board names stay off it, by design."""

_PLACEHOLDER_LABEL = "NO PUBLIC URL"
_PLACEHOLDER_NOTE = "HELD LOCALLY · NOT PUBLISHED"

_MAX_DIRECTION_CHARS = 240
"""The scene is caller text printed on paperwork; a runaway line breaks layout."""

# A china marker never closes a circle cleanly — it overshoots. The path is an
# ellipse whose second sweep runs slightly wide and carries past the start,
# stroked with a non-scaling width so it survives being stretched across a
# 16:9 plate. Rotated a few degrees because a hand never draws one level.
_GREASE_MARK = (
    '<svg class="mark" viewBox="0 0 200 150" preserveAspectRatio="none" '
    'aria-hidden="true" focusable="false">'
    '<path d="M170 62 C170 30 136 12 100 12 C58 12 22 36 22 72 '
    "C22 110 60 138 104 138 C148 138 180 112 180 74 "
    'C180 48 162 28 136 18" '
    'fill="none" stroke="currentColor" stroke-width="4" stroke-linecap="round" '
    'vector-effect="non-scaling-stroke"/></svg>'
)

_STYLE = """
*, *::before, *::after { box-sizing: border-box; }

:root {
  --paper-0: #FFFFFF;
  --paper-50: #FCF9F9;
  --paper-100: #F6F3F3;
  --paper-200: #E9E6E6;
  --paper-300: #D7D4D3;
  --paper-400: #A49F9E;
  --paper-500: #76706F;
  --paper-600: #585352;
  --paper-900: #1A1817;
  --bg: #F6F3F3;
  --surface: #FCF9F9;
  --plate: #E9E6E6;
  --ink: #25211F;
  --ink-2: #585352;
  --muted: #76706F;
  --rule: #D7D4D3;
  --mark: #D8402B;
  --on-mark: #FFFFFF;
  --destructive: #B3261E;
  --font-mono: "Courier Prime", "Courier New", Courier, monospace;
  --font-ui: "Public Sans", -apple-system, "Helvetica Neue", Arial, sans-serif;
}

/* The dim print room: warm grey, never blue-black, never neon. */
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #1A1817;
    --surface: #211D1B;
    --plate: #2B2727;
    --ink: #F6F3F3;
    --ink-2: #A49F9E;
    --muted: #A49F9E;
    --rule: #3A3432;
    --mark: #F16D58;
    --on-mark: #1A1817;
    --destructive: #F2857E;
  }
}
:root[data-theme="dark"] {
  --bg: #1A1817;
  --surface: #211D1B;
  --plate: #2B2727;
  --ink: #F6F3F3;
  --ink-2: #A49F9E;
  --muted: #A49F9E;
  --rule: #3A3432;
  --mark: #F16D58;
  --on-mark: #1A1817;
  --destructive: #F2857E;
}

body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-ui);
  font-size: 16px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}

.sheet {
  max-width: 1080px;
  margin: 0 auto;
  padding: 32px 24px 40px;
  background: var(--surface);
  border-left: 1px solid var(--rule);
  border-right: 1px solid var(--rule);
  min-height: 100vh;
}

.head {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  justify-content: space-between;
  align-items: baseline;
  border-bottom: 1px solid var(--ink);
  padding-bottom: 12px;
}
.wordmark {
  font-family: var(--font-mono);
  font-weight: 700;
  font-size: 18px;
  letter-spacing: 0.14em;
}
.head__count { font-family: var(--font-mono); font-size: 12px; letter-spacing: 0.1em; }
.head__count b { font-weight: 700; }

.spec {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 18px;
  margin: 12px 0 0;
  padding: 0;
  list-style: none;
  font-family: var(--font-mono);
  font-size: 11px;
  letter-spacing: 0.08em;
  color: var(--muted);
  text-transform: uppercase;
}
.spec b { color: var(--ink-2); font-weight: 700; }

.direction {
  margin: 16px 0 0;
  padding: 10px 12px;
  border-left: 2px solid var(--rule);
  font-family: var(--font-mono);
  font-size: 13px;
  color: var(--ink-2);
  max-width: 68ch;
}
.direction span {
  display: block;
  font-size: 10px;
  letter-spacing: 0.12em;
  color: var(--muted);
  margin-bottom: 4px;
}

.law {
  margin: 18px 0 14px;
  font-family: var(--font-mono);
  font-size: 11px;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--muted);
}
.law b { color: var(--ink); font-weight: 700; }

.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
  gap: 16px 14px;
}

.frame { margin: 0; display: flex; flex-direction: column; gap: 6px; break-inside: avoid; }
.plate {
  position: relative;
  aspect-ratio: 4 / 3;
  overflow: hidden;
  background: var(--plate);
  border: 1px solid var(--rule);
}
.shot { display: block; width: 100%; height: 100%; object-fit: cover; }

.frame--lead { grid-column: span 2; }
.frame--lead .plate { aspect-ratio: 16 / 9; border: 2px solid var(--ink); }
@media (max-width: 560px) {
  .frame--lead { grid-column: auto; }
  .frame--lead .plate { aspect-ratio: 4 / 3; }
}

.frame--dropped .plate { border-style: dashed; }
.frame--dropped .shot { opacity: 0.55; }

/* The stamp reverses out of the ink chip. Its text is --surface, not a fixed
   paper value: on the dim ground --ink IS near-white, and a paper-on-paper
   stamp is an invisible slot number. */
.slot {
  position: absolute;
  left: 0;
  bottom: 0;
  padding: 3px 7px;
  background: var(--ink);
  color: var(--surface);
  font-family: var(--font-mono);
  font-weight: 700;
  font-size: 10px;
  letter-spacing: 0.12em;
}
.frame--lead .slot { background: var(--mark); color: var(--on-mark); }

.mark {
  position: absolute;
  left: 3%;
  top: 3%;
  width: 94%;
  height: 94%;
  color: var(--mark);
  transform: rotate(-3.2deg);
  pointer-events: none;
}

.ph {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 4px;
  padding: 8px;
  text-align: center;
  border: 1px dashed var(--rule);
  background: var(--surface);
  font-family: var(--font-mono);
  font-size: 11px;
  letter-spacing: 0.1em;
  color: var(--muted);
}
.ph em { font-style: normal; font-size: 9px; letter-spacing: 0.08em; color: var(--paper-400); }

.why {
  font-family: var(--font-mono);
  font-size: 11px;
  line-height: 1.45;
  color: var(--ink-2);
}
.verdict {
  display: block;
  margin-top: 3px;
  font-size: 10px;
  letter-spacing: 0.1em;
  color: var(--destructive);
}

.foot { margin-top: 28px; border-top: 1px solid var(--ink); padding-top: 12px; }
.slate {
  font-family: var(--font-mono);
  font-size: 12px;
  letter-spacing: 0.1em;
}
.foot__note {
  margin: 8px 0 0;
  font-family: var(--font-mono);
  font-size: 10px;
  letter-spacing: 0.08em;
  color: var(--muted);
  text-transform: uppercase;
}

@media print {
  body { background: #FFFFFF; }
  .sheet { border: 0; min-height: 0; }
}
"""


def slate_line(count: int, model: str, date: str) -> str:
    """Build the export slate, verbatim to the brand spec.

    The public-surface form drops the board name: it is the user's own and
    never gets printed on anything that leaves their hands.

    Args:
        count: References on the sheet.
        model: Target model key the set was fitted to.
        date: Caller-supplied date string; this module never invents one.

    Returns:
        ``"<n> REFS · <model> · <date> · MADE WITH SETWALL"``.
    """
    return f"{count} REFS · {model} · {date} · {SLATE_MARK}"


def default_filename(selection: dict[str, Any]) -> str:
    """Name a sheet file stably, so re-rendering the same serve overwrites it.

    Keyed on ``event_id`` when the serve was logged, and otherwise on a digest
    of the payload itself — two identical selections should not litter the
    assets directory with two files.
    """
    event_id = selection.get("event_id")
    if event_id not in (None, ""):
        stem = str(event_id)
    else:
        blob = json.dumps(selection, sort_keys=True, default=str).encode("utf-8")
        stem = hashlib.sha256(blob).hexdigest()[:16]
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in stem)
    return f"contact-sheet-{safe}.html"


def render_contact_sheet(selection: dict[str, Any], *, model: str, date: str) -> str:
    """Render a ``select_references`` payload as a self-contained HTML sheet.

    Args:
        selection: The payload ``pipeline.select_references`` returns —
            ``images`` (each with ``position``, ``url``, ``local_path``,
            ``why``), plus ``model``, ``capacity``, ``event_id``, ``curation``
            and the nested ``selection`` describe block. Extra keys are
            ignored; missing ones degrade to an honest blank rather than a
            crash, because a sheet is shown to a client.
        model: Target model for the header and slate line. Falls back to the
            payload's own ``model`` when empty.
        date: Date string for the slate. Passed in, never generated here — a
            renderer that reads the clock is untestable and would stamp the
            render date onto a sheet re-made months later.

    Returns:
        A complete HTML document.

    Raises:
        SetwallError: If handed an error response instead of a selection.
    """
    if "error" in selection:
        raise SetwallError(
            f"Cannot draw a contact sheet from an error response: "
            f"{selection.get('message') or selection['error']}"
        )

    target = model or str(selection.get("model") or "UNSPECIFIED")
    images = selection.get("images")
    images = list(images) if isinstance(images, list) else []
    ordered = sorted(
        (img for img in images if isinstance(img, dict)),
        key=lambda img: _slot_of(img, default=len(images)),
    )

    dropped = _dropped_slots(selection)
    frames = "\n".join(
        _frame(img, ordinal, is_lead=(ordinal == 1), dropped=dropped)
        for ordinal, img in enumerate(ordered, start=1)
    )
    if not ordered:
        frames = (
            '<p class="ph" style="aspect-ratio:auto;padding:32px">NO REFERENCES SELECTED'
            "<em>THE RANKER RETURNED AN EMPTY SET</em></p>"
        )

    slate = slate_line(len(ordered), target, date)
    body = "\n".join(
        part
        for part in (
            _head(selection, target, len(ordered)),
            _direction(selection),
            _law(len(ordered)),
            f'<div class="grid">\n{frames}\n</div>',
            _foot(selection, slate, dropped),
        )
        if part
    )
    return _document(target, body)


def _document(target: str, body: str) -> str:
    """Wrap the sheet in a document. Title carries the model, never a board."""
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>Setwall selects · {escape(target)}</title>\n"
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
        "family=Courier+Prime:wght@400;700&family=Public+Sans:wght@400;600"
        '&display=swap">\n'
        f"<style>{_STYLE}</style>\n"
        "</head>\n<body>\n"
        f'<main class="sheet">\n{body}\n</main>\n'
        "</body>\n</html>\n"
    )


def _head(selection: dict[str, Any], target: str, count: int) -> str:
    """Wordmark, the count, the target model, and the ranking spec as facts."""
    capacity = selection.get("capacity")
    capacity_text = ""
    if isinstance(capacity, int) and capacity > 0:
        capacity_text = f" OF {capacity}"
    inner = selection.get("selection")
    inner = inner if isinstance(inner, dict) else {}

    spec: list[str] = [f"<li>MODEL <b>{escape(target)}</b></li>"]
    order = inner.get("order")
    if order:
        spec.append(f"<li>ORDER <b>{escape(str(order))}</b></li>")
    diversity = inner.get("diversity")
    if isinstance(diversity, (int, float)):
        spec.append(f"<li>DIVERSITY <b>{diversity:.2f}</b></li>")
    considered = inner.get("considered")
    if isinstance(considered, int):
        spec.append(f"<li>CONSIDERED <b>{considered}</b></li>")
    if inner.get("preference_steering"):
        spec.append("<li>STEERED <b>YES</b></li>")

    return (
        '<header class="head">\n'
        '<div class="wordmark">SETWALL · SELECTS</div>\n'
        f'<div class="head__count"><b>{count}</b> REFS{escape(capacity_text)} · '
        f"{escape(target)}</div>\n"
        "</header>\n"
        f'<ul class="spec">{"".join(spec)}</ul>'
    )


def _direction(selection: dict[str, Any]) -> str:
    """The caller's scene, as written. It is direction, not a board name."""
    scene = selection.get("scene")
    if not isinstance(scene, str) or not scene.strip():
        return ""
    text = scene.strip()
    if len(text) > _MAX_DIRECTION_CHARS:
        text = text[: _MAX_DIRECTION_CHARS - 1].rstrip() + "…"
    return f'<p class="direction"><span>DIRECTION</span>{escape(text)}</p>'


def _law(count: int) -> str:
    """Say why slot 1 is drawn bigger. The emphasis is a claim, so state it."""
    if count < 2:
        return (
            '<p class="law"><b>Slot 01 leads.</b> Models address references '
            "positionally and weight the earliest slot hardest.</p>"
        )
    return (
        '<p class="law"><b>Slot 01 leads.</b> Models address references positionally '
        "— @image-1 first — and weight the early slots hardest. The order is the "
        "instruction; the circle marks the frame that carries it.</p>"
    )


def _foot(selection: dict[str, Any], slate: str, dropped: set[int]) -> str:
    """Slate line, plus the notes the payload actually carries."""
    notes: list[str] = []
    curation = selection.get("curation")
    if isinstance(curation, dict):
        judges = curation.get("judges_counted")
        judge_text = f"{judges} JUDGES" if isinstance(judges, int) else "JUDGED"
        notes.append(
            f"CURATION · {judge_text} · {len(dropped)} DROP"
            f"{'S' if len(dropped) != 1 else ''} ADVISED · NOTHING REMOVED"
        )
    event_id = selection.get("event_id")
    if event_id not in (None, ""):
        notes.append(f"EVENT {escape(str(event_id))}")
    inner = selection.get("selection")
    if isinstance(inner, dict):
        for note in inner.get("notes") or []:
            notes.append(escape(str(note)).upper())

    note_html = f'<p class="foot__note">{" · ".join(notes)}</p>' if notes else ""
    return (
        '<footer class="foot">\n'
        f'<div class="slate">{escape(slate)}</div>\n{note_html}\n'
        "</footer>"
    )


def _frame(img: dict[str, Any], ordinal: int, *, is_lead: bool, dropped: set[int]) -> str:
    """One take: plate, slot stamp, the ranker's sentence."""
    slot = _slot_of(img, default=ordinal - 1) + 1
    classes = ["frame"]
    if is_lead:
        classes.append(LEAD_CLASS)
    if slot - 1 in dropped:
        classes.append(DROPPED_CLASS)

    stamp = f"{slot:02d} · LEADS" if is_lead else f"{slot:02d}"
    url = img.get("url")
    if _displayable(url):
        plate = (
            f'<img class="shot" src="{escape(str(url), quote=True)}" '
            f'alt="Reference in slot {slot:02d}" loading="lazy">'
        )
    else:
        plate = (
            f'<div class="ph">[{_PLACEHOLDER_LABEL}]'
            f"<em>{escape(_PLACEHOLDER_NOTE)}</em></div>"
        )

    circle = _GREASE_MARK if is_lead else ""
    why = img.get("why")
    why_html = escape(str(why)) if isinstance(why, str) and why.strip() else "&nbsp;"
    verdict = '<span class="verdict">JUDGES: DROP</span>' if slot - 1 in dropped else ""

    return (
        f'<figure class="{" ".join(classes)}" data-slot="{slot:02d}">'
        f'<div class="plate">{plate}{circle}'
        f'<div class="slot">{stamp}</div></div>'
        f'<figcaption class="why">{why_html}{verdict}</figcaption>'
        "</figure>"
    )


def _displayable(url: object) -> bool:
    """Only http(s) reaches ``src``.

    A ``local_path`` renders as a broken image on every machine but this one,
    and any other scheme in a src attribute is either useless or hostile.
    """
    if not isinstance(url, str) or not url.strip():
        return False
    return urlsplit(url.strip()).scheme in ("http", "https")


def _slot_of(img: dict[str, Any], *, default: int) -> int:
    """Read the 0-based position, falling back to arrival order.

    ``position`` is 0-based at both ends of the propensity log; the sheet is
    the one place it becomes 1-based, and it happens exactly here.
    """
    position = img.get("position")
    if isinstance(position, int) and not isinstance(position, bool) and position >= 0:
        return position
    return default


def _dropped_slots(selection: dict[str, Any]) -> set[int]:
    """Which 0-based slots the curation judges voted to drop, if they ran.

    The join is by content hash: the flat ``images`` list carries no hash, so
    positions come from the nested describe block that does.
    """
    curation = selection.get("curation")
    if not isinstance(curation, dict):
        return set()
    drops = {str(h) for h in (curation.get("drops") or [])}
    if not drops:
        return set()
    inner = selection.get("selection")
    inner = inner if isinstance(inner, dict) else {}
    slots: set[int] = set()
    for entry in inner.get("images") or []:
        if not isinstance(entry, dict):
            continue
        position = entry.get("position")
        if isinstance(position, int) and str(entry.get("content_hash")) in drops:
            slots.add(position)
    return slots
