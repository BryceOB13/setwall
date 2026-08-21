"""Tests for recovering from a content-policy refusal."""

from __future__ import annotations

import pytest

from setwall.exceptions import ContentRejectedError, GenerationError
from setwall.generation import generate_with_narrowing, narrowing_ladder
from setwall.generation.transport import ImageRef


def _refs(n: int) -> list[ImageRef]:
    return [ImageRef(data=b"x", mime="image/png", origin=f"r{i}") for i in range(n)]


@pytest.mark.parametrize(
    "total,expected",
    [(20, [20, 10, 5]), (4, [4, 2, 1]), (1, [1]), (2, [2, 1]), (0, [])],
)
def test_ladder_halves_and_stops(total, expected):
    assert narrowing_ladder(total) == expected


def test_ladder_never_repeats_a_size():
    sizes = narrowing_ladder(3, attempts=6)
    assert len(sizes) == len(set(sizes))


async def test_first_attempt_wins_when_nothing_is_refused():
    seen: list[int] = []

    async def call(images):
        seen.append(len(images))
        return "ok"

    result, report = await generate_with_narrowing(_refs(20), call)
    assert result == "ok"
    assert seen == [20]
    assert not report.narrowed


async def test_narrows_until_the_provider_accepts():
    async def call(images):
        if len(images) > 5:
            raise ContentRejectedError("nope", rejected_field="image_urls")
        return "ok"

    result, report = await generate_with_narrowing(_refs(20), call)
    assert result == "ok"
    assert report.attempts == [20, 10, 5]
    assert report.succeeded_with == 5
    assert report.dropped == 15
    assert "refused the full set" in report.describe()["note"]


async def test_keeps_the_strongest_references():
    """Selection ranked them; narrowing must drop from the tail, not the head."""
    kept: list[str] = []

    async def call(images):
        if len(images) > 2:
            raise ContentRejectedError("nope")
        kept.extend(i.origin for i in images)
        return "ok"

    await generate_with_narrowing(_refs(8), call)
    assert kept == ["r0", "r1"]


async def test_gives_up_with_a_legible_message():
    async def call(images):
        raise ContentRejectedError("always refused", rejected_field="image_urls")

    with pytest.raises(ContentRejectedError, match="tried 8, 4, 2"):
        await generate_with_narrowing(_refs(8), call)


async def test_other_failures_are_not_retried():
    """Auth and transport errors cost money to retry and would not be helped."""
    calls = 0

    async def call(images):
        nonlocal calls
        calls += 1
        raise GenerationError("provider is down")

    with pytest.raises(GenerationError, match="provider is down"):
        await generate_with_narrowing(_refs(8), call)
    assert calls == 1


async def test_empty_selection_rejected():
    async def call(images):
        return "ok"

    with pytest.raises(ValueError, match="at least one reference"):
        await generate_with_narrowing([], call)


def test_content_rejection_is_a_generation_error():
    """So existing handlers still catch it, but callers can be specific."""
    assert issubclass(ContentRejectedError, GenerationError)
