"""An offline report must distinguish measurements from missing evidence."""

from pathlib import Path

import numpy as np
import pytest

from setwall.benchmark import evaluate


def corpus(tmp_path: Path, **changes) -> Path:
    values = dict(
        vectors=np.eye(3, dtype=np.float32),
        queries=np.eye(3, dtype=np.float32)[:1],
        hashes=np.array(["a", "b", "c"]),
        judgments=np.array([[3.0, 0.0, 0.0]]),
    )
    values.update(changes)
    path = tmp_path / "corpus.npz"
    np.savez(path, **values)
    return path


def test_known_relevance_scores(tmp_path):
    report = evaluate(corpus(tmp_path), k=1, repeats=1)
    for arm in report["arms"].values():
        assert arm["queries"][0]["ndcg_at_k"] == pytest.approx(1.0)
        assert arm["queries"][0]["precision_at_k"] == 1.0
        assert arm["queries"][0]["ordered_hashes"] == ["a"]
    assert len(report["input_sha256"]) == 64


def test_unjudged_is_not_a_quality_claim(tmp_path):
    path = tmp_path / "unjudged.npz"
    np.savez(path, vectors=np.eye(2), queries=np.eye(2), hashes=np.array(["a", "b"]))
    report = evaluate(path, k=6, repeats=1)
    assert not report["has_human_judgments"]
    assert report["actual_k"] == 2
    assert report["arms"]["setwall_mmr"]["queries"][0]["ndcg_at_k"] is None


def test_no_relevant_images_is_not_perfect_ndcg(tmp_path):
    report = evaluate(corpus(tmp_path, judgments=np.zeros((1, 3))), repeats=1)
    row = report["arms"]["setwall_mmr"]["queries"][0]
    assert row["ndcg_at_k"] is None
    assert row["precision_at_k"] == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"hashes": np.array(["a", "a", "c"])},
        {"queries": np.ones((1, 4))},
        {"queries": np.zeros((1, 3))},
        {"judgments": np.ones((1, 2))},
        {"judgments": np.array([[np.nan, 1, 0]])},
        {"judgments": np.array([[4, 1, 0]])},
    ],
)
def test_invalid_corpus_fails_before_reporting(tmp_path, changes):
    with pytest.raises(ValueError):
        evaluate(corpus(tmp_path, **changes))
