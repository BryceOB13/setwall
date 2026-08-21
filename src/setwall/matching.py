"""Pin-to-query relevance scoring.

Operates on cached pin analyses (no extra API calls). Scores each analyzed pin
by token overlap between the user query and the analysis fields, with a
weighted boost for subject/atmosphere matches since "what is happening in the
picture" lives there.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


_FIELD_WEIGHTS: dict[str, float] = {
    "subjects": 3.0,
    "atmosphere": 2.5,
    "mood": 2.0,
    "style": 2.0,
    "lighting": 1.5,
    "textures": 1.5,
    "composition": 1.0,
    "era_aesthetic": 1.0,
    "color_temperature": 0.5,
    "saturation_level": 0.5,
}

_STOPWORDS: set[str] = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or",
    "is", "are", "was", "were", "with", "by", "from", "this", "that",
    "it", "as", "be", "has", "have", "had", "but", "not", "no",
}


def _tokens(text: str) -> set[str]:
    if not text:
        return set()
    tokens = re.findall(r"[A-Za-z][A-Za-z\-]+", text.lower())
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 2}


def _field_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    if isinstance(value, dict):
        return " ".join(str(v) for v in value.values())
    return str(value)


def score_pin(query_tokens: set[str], analysis_json: str | dict[str, Any]) -> float:
    """Compute weighted token-overlap score between a query and a pin analysis."""
    if isinstance(analysis_json, str):
        try:
            analysis = json.loads(analysis_json)
        except (json.JSONDecodeError, TypeError):
            return 0.0
    else:
        analysis = analysis_json or {}

    if not query_tokens:
        return 0.0

    score = 0.0
    for field, weight in _FIELD_WEIGHTS.items():
        field_tokens = _tokens(_field_text(analysis.get(field)))
        hits = len(field_tokens & query_tokens)
        if hits:
            score += weight * hits
    return score


def rank_pins_by_query(
    pins: list[dict[str, Any]],
    query: str,
    *,
    limit: int = 6,
    min_score: float = 0.5,
) -> list[dict[str, Any]]:
    """Return the top-``limit`` pins from ``pins`` sorted by relevance to ``query``.

    Each pin dict is expected to contain at least ``analysis_json`` (string) or
    ``analysis`` (dict). Pins missing analysis are skipped.

    Returns:
        Annotated pin dicts with an extra ``_match_score`` key, ordered desc.
    """
    qtokens = _tokens(query)
    if not qtokens:
        logger.debug("rank_pins_by_query: empty query tokens, returning first %d pins", limit)
        return pins[:limit]

    scored: list[tuple[float, dict[str, Any]]] = []
    for p in pins:
        analysis = p.get("analysis") or p.get("analysis_json")
        if not analysis:
            continue
        s = score_pin(qtokens, analysis)
        if s >= min_score:
            scored.append((s, {**p, "_match_score": s}))

    scored.sort(key=lambda x: x[0], reverse=True)
    result = [p for _, p in scored[:limit]]
    logger.info(
        "rank_pins_by_query: %d/%d pins scored >= %.1f; returning top %d",
        len(scored), len(pins), min_score, len(result),
    )
    return result
