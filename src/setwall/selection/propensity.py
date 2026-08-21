"""The serve-time log, which is the one thing that cannot be retrofitted.

Feedback on a ranked list is position-biased: slot 1 is kept far more often than
an equally good slot 12, simply for being first. Train an adapter on raw
kept/not-kept and it learns to imitate the current ranker rather than the user
(Joachims, WSDM'17). Inverse-propensity weighting corrects for it, and it needs
**the slot position and the probability the reference was shown with, recorded
at the moment of serving**. Neither can be reconstructed afterwards. Every
session of real usage collected without this is permanently contaminated.

Two rules the schema follows, both found by measurement:

**Log facts, never labels.** No verdict column, no "coverage: UNCOVERED", no
band. A verdict bakes today's provisional constants into permanent data, and
today's constants have already been refuted twice. Raw numbers let any future
threshold be re-derived from data already collected.

**Log enough to reproduce the selection.** The measurements this project reasons
about have not been reproducible from the repository — demo manifests recorded a
slug and a URL and no scene string, no per-image score, and the script that
wrote them was deleted. A row here should let someone re-run the ranking and get
the same answer, or the row is an anecdote.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import aiosqlite

logger = logging.getLogger(__name__)

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS selection_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    served_at TEXT NOT NULL,
    account_id TEXT,
    board_url TEXT NOT NULL,
    project TEXT,
    scene TEXT NOT NULL,
    scene_hash TEXT NOT NULL,
    embedder TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    pool_size INTEGER NOT NULL,
    k_requested INTEGER,
    k_resolved INTEGER NOT NULL,
    diversity REAL NOT NULL,
    order_strategy TEXT NOT NULL,
    model_key TEXT,
    rng_seed INTEGER,
    steered INTEGER NOT NULL DEFAULT 0,
    relevance_best REAL,
    relevance_median REAL,
    relevance_at_k REAL
);

CREATE TABLE IF NOT EXISTS selection_slots (
    event_id INTEGER NOT NULL REFERENCES selection_events(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    relevance REAL NOT NULL,
    novelty REAL,
    reputation REAL,
    propensity REAL,
    facet TEXT,
    slot_group TEXT,
    PRIMARY KEY (event_id, position)
);

CREATE TABLE IF NOT EXISTS selection_outcomes (
    event_id INTEGER NOT NULL REFERENCES selection_events(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    kept INTEGER,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (event_id, position)
);

CREATE INDEX IF NOT EXISTS idx_slots_hash ON selection_slots(content_hash);
CREATE INDEX IF NOT EXISTS idx_events_board ON selection_events(board_url);
"""


@dataclass(frozen=True, slots=True)
class ServedSlot:
    """One reference as it was actually shown."""

    position: int
    content_hash: str
    relevance: float
    novelty: float | None = None
    reputation: float | None = None
    propensity: float | None = None
    """Probability this image occupied this slot, given the sampling that ran.

    ``None`` means the draw was deterministic — which is itself the fact worth
    recording, because a deterministic serve has propensity 1 and needs no
    correction, while an unlogged stochastic one cannot be corrected at all.
    """

    facet: str | None = None
    slot_group: str | None = None


@dataclass(slots=True)
class SelectionEvent:
    """Everything needed to reproduce one serve, and to debias its feedback."""

    board_url: str
    scene: str
    embedder: str
    dimensions: int
    pool_size: int
    k_resolved: int
    diversity: float
    order_strategy: str
    slots: list[ServedSlot] = field(default_factory=list)
    account_id: str | None = None
    project: str | None = None
    k_requested: int | None = None
    model_key: str | None = None
    rng_seed: int | None = None
    steered: bool = False
    relevance_best: float | None = None
    relevance_median: float | None = None
    relevance_at_k: float | None = None
    served_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def scene_hash(self) -> str:
        """Stable id for the query text, so identical scenes group without
        storing the string twice."""
        import hashlib

        return hashlib.sha256(self.scene.encode()).hexdigest()[:16]

    def describe(self) -> dict[str, Any]:
        return {
            "board_url": self.board_url,
            "scene_hash": self.scene_hash,
            "pool_size": self.pool_size,
            "served": len(self.slots),
            "steered": self.steered,
            "relevance_best": self.relevance_best,
        }


async def init_schema(db: aiosqlite.Connection) -> None:
    """Create the log tables, moving aside incompatible namesakes."""
    from ..database import ensure_table_shape

    await ensure_table_shape(
        db, "selection_events",
        {"served_at", "board_url", "scene_hash", "embedder", "k_resolved"},
    )
    await ensure_table_shape(
        db, "selection_slots", {"event_id", "position", "content_hash", "relevance"}
    )
    await db.executescript(CREATE_SQL)
    await db.commit()


async def record(db: aiosqlite.Connection, event: SelectionEvent) -> int:
    """Write one serve. Returns the event id, which outcomes are keyed on.

    Called on the serving path, so it must be cheap and must never take a
    selection down with it: a failed write loses training data, while a raised
    exception loses the user's result.
    """
    try:
        cur = await db.execute(
            """
            INSERT INTO selection_events (
                served_at, account_id, board_url, project, scene, scene_hash,
                embedder, dimensions, pool_size, k_requested, k_resolved,
                diversity, order_strategy, model_key, rng_seed, steered,
                relevance_best, relevance_median, relevance_at_k
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                event.served_at, event.account_id, event.board_url, event.project,
                event.scene, event.scene_hash, event.embedder, event.dimensions,
                event.pool_size, event.k_requested, event.k_resolved, event.diversity,
                event.order_strategy, event.model_key, event.rng_seed,
                int(event.steered), event.relevance_best, event.relevance_median,
                event.relevance_at_k,
            ),
        )
        event_id = int(cur.lastrowid or 0)
        await db.executemany(
            """
            INSERT INTO selection_slots (
                event_id, position, content_hash, relevance, novelty,
                reputation, propensity, facet, slot_group
            ) VALUES (?,?,?,?,?,?,?,?,?)
            ON CONFLICT(event_id, position) DO NOTHING
            """,
            [
                (event_id, s.position, s.content_hash, s.relevance, s.novelty,
                 s.reputation, s.propensity, s.facet, s.slot_group)
                for s in event.slots
            ],
        )
        await db.commit()
        return event_id
    except Exception:
        # Losing a log row costs training data; raising costs the user their
        # selection. The first is recoverable, the second is not.
        logger.exception("Could not record selection event for %s", event.board_url)
        return 0


async def record_outcome(
    db: aiosqlite.Connection, event_id: int, position: int, kept: bool
) -> None:
    """Record whether the reference at one slot was kept.

    Keyed on ``(event_id, position)`` rather than on the content hash, because
    the whole point is to know *which slot* the judgement was made about. An
    outcome without its position is the contaminated data this module exists to
    prevent.
    """
    await db.execute(
        """
        INSERT INTO selection_outcomes (event_id, position, kept, recorded_at)
        VALUES (?,?,?,?)
        ON CONFLICT(event_id, position) DO UPDATE SET
            kept = excluded.kept, recorded_at = excluded.recorded_at
        """,
        (event_id, position, int(kept), datetime.now(UTC).isoformat()),
    )
    await db.commit()


async def served_positions(
    db: aiosqlite.Connection, event_id: int
) -> set[int] | None:
    """The slot positions actually served for one event, or None if no event.

    The write path's gate: outcomes are only meaningful on slots that exist,
    and event ids are guessable integers, so callers must be checked against
    what was really served before their judgement lands in the log.
    """
    cur = await db.execute(
        "SELECT 1 FROM selection_events WHERE id = ?", (event_id,)
    )
    if await cur.fetchone() is None:
        return None
    cur = await db.execute(
        "SELECT position FROM selection_slots WHERE event_id = ?", (event_id,)
    )
    return {row[0] for row in await cur.fetchall()}


async def training_pairs(
    db: aiosqlite.Connection, *, min_events: int = 1
) -> list[dict[str, Any]]:
    """Every judged slot, with what is needed to weight it.

    Returns rows carrying position and propensity alongside the outcome, so a
    consumer can apply inverse-propensity weighting rather than treating a slot-1
    keep and a slot-12 keep as equal evidence.
    """
    cur = await db.execute(
        """
        SELECT e.id, e.scene, e.scene_hash, e.embedder, e.pool_size, e.k_resolved,
               s.position, s.content_hash, s.relevance, s.propensity, s.facet,
               o.kept
        FROM selection_outcomes o
        JOIN selection_slots s ON s.event_id = o.event_id AND s.position = o.position
        JOIN selection_events e ON e.id = o.event_id
        ORDER BY e.id, s.position
        """
    )
    rows = await cur.fetchall()
    out = [
        {
            "event_id": r[0], "scene": r[1], "scene_hash": r[2], "embedder": r[3],
            "pool_size": r[4], "k_resolved": r[5], "position": r[6],
            "content_hash": r[7], "relevance": r[8],
            # A deterministic serve has propensity 1: it was always going to be
            # shown, so its evidence needs no correction.
            "propensity": r[9] if r[9] is not None else 1.0,
            "facet": r[10], "kept": bool(r[11]),
        }
        for r in rows
    ]
    if len({r["event_id"] for r in out}) < min_events:
        return []
    return out


def as_jsonl(events: list[SelectionEvent]) -> str:
    """Render events for an external sink, one JSON object per line."""
    return "\n".join(
        json.dumps({**e.describe(), "slots": [s.__dict__ for s in e.slots]})
        for e in events
    )
