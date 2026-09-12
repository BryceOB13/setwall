"""Tests for the curation vote — the logic that decides a charged verdict."""

from __future__ import annotations

from setwall.selection.curation import CurationVerdict, parse_judge, tally

HASHES = [f"hash{i}" for i in range(1, 7)]


def _judge(drops=(), conflicts=()):
    return {
        "drops": [{"index": i, "reason": r} for i, r in drops],
        "conflicts": [{"a": a, "b": b, "reason": r} for a, b, r in conflicts],
    }


def test_majority_drops_and_singletons_do_not():
    """One judge is noise until proven otherwise — the experiment's rule."""
    verdict = tally([
        _judge(drops=[(2, "text leak"), (5, "duplicate")]),
        _judge(drops=[(2, "legible sign")]),
        _judge(drops=[(4, "off-scene")]),
    ], HASHES)
    dropped = {d["content_hash"] for d in verdict.drops}
    assert dropped == {"hash2"}
    assert "hash5" in verdict.keeps and "hash4" in verdict.keeps


def test_a_failed_judge_is_excluded_not_guessed():
    verdict = tally([
        _judge(drops=[(3, "dup")]), None, _judge(drops=[(3, "dup")]),
    ], HASHES)
    assert verdict.judges_counted == 2
    assert {d["content_hash"] for d in verdict.drops} == {"hash3"}


def test_one_counted_judge_charges_nothing():
    """A single opinion is never a charged verdict."""
    verdict = tally([_judge(drops=[(1, "x"), (2, "y")]), None, None], HASHES)
    assert verdict.judges_counted == 1
    assert not verdict.drops
    assert verdict.keeps == tuple(HASHES)


def test_zero_judges_keeps_everything():
    verdict = tally([None, None, None], HASHES)
    assert verdict.judges_counted == 0 and not verdict.drops


def test_conflicts_need_agreement_and_ship_as_advisory():
    """Pair-level explanations fragment agreement; only echoed pairs surface."""
    verdict = tally([
        _judge(conflicts=[(1, 2, "palette"), (3, 4, "dup")]),
        _judge(conflicts=[(2, 1, "lighting")]),   # same pair, reversed order
        _judge(conflicts=[(5, 6, "era")]),
    ], HASHES)
    pairs = {(c["a"], c["b"]) for c in verdict.advisory_conflicts}
    assert pairs == {("hash1", "hash2")}
    assert not any(d for d in verdict.drops), "conflicts alone never drop"


def test_unanimity_is_reported_because_it_prices_differently():
    unanimous = tally([_judge(drops=[(2, "a")])] * 3, HASHES)
    split = tally([
        _judge(drops=[(2, "a")]), _judge(drops=[(2, "b")]), _judge(),
    ], HASHES)
    assert unanimous.unanimous is True
    assert split.unanimous is False


def test_parse_tolerates_fenced_json_and_rejects_garbage():
    fenced = (
        'Here you go:\n```json\n'
        '{"drops": [{"index": 2, "reason": "dup"}], "conflicts": [], "keep_order": [1,3]}'
        '\n```'
    )
    parsed = parse_judge(fenced, 6)
    assert parsed is not None and parsed["drops"][0]["index"] == 2
    assert parse_judge("I could not decide.", 6) is None


def test_parse_discards_out_of_range_indexes():
    """A judge hallucinating image 9 of 6 must not vote on it."""
    parsed = parse_judge(
        '{"drops": [{"index": 9, "reason": "x"}, {"index": 3, "reason": "y"}], "conflicts": []}', 6
    )
    assert parsed is not None
    assert [d["index"] for d in parsed["drops"]] == [3]


def test_verdict_describe_says_nothing_was_removed():
    verdict = CurationVerdict(
        keeps=("a",), drops=(), advisory_conflicts=(),
        judges_counted=3, unanimous=False, model="m",
    )
    assert "caller's move" in verdict.describe()["note"]
