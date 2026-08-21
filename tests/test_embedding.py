"""Tests for the hosted embedding layer.

The load-bearing case is provenance: comparing vectors from two different models
returns confidently wrong pictures without raising, so the store must refuse to
mix them rather than trusting callers to remember.
"""

from __future__ import annotations

import numpy as np
import pytest

from setwall.database import init_db
from setwall.embedding import (
    EmbedderProfile,
    EmbeddingError,
    QueryVectorCache,
    VectorStore,
    blob_to_vector,
    normalize,
    normalize_query,
    vector_to_blob,
)


@pytest.fixture
async def store(tmp_path):
    db = await init_db(str(tmp_path / "e.sqlite"))
    s = VectorStore(db, model_key="acme/embed-1", dim=4)
    await s.init_schema()
    yield s
    await db.close()


def _vecs(n: int, dim: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed=n)
    return normalize(rng.random((n, dim), dtype=np.float32))


# ─── Profiles ───


def _profile(**kw) -> EmbedderProfile:
    base = {
        "key": "acme/embed-1",
        "provider": "acme",
        "endpoint": "embed-1",
        "dimensions": 1024,
        "shared_image_text_space": True,
    }
    base.update(kw)
    return EmbedderProfile(**base)


def test_a_text_only_model_is_rejected():
    """Retrieval by scene description is impossible without a shared space."""
    profile = _profile(shared_image_text_space=False)
    with pytest.raises(EmbeddingError, match="one comparable space"):
        profile.require_shared_space()


def test_a_multimodal_model_passes():
    _profile().require_shared_space()  # does not raise


def test_zero_dimensions_rejected():
    with pytest.raises(EmbeddingError, match="dimensions must be positive"):
        _profile(dimensions=0)


def test_index_cost_estimate():
    profile = _profile(cost_per_1k_images_usd=0.10)
    assert profile.estimate_index_cost_usd(100_000) == pytest.approx(10.0)
    assert _profile().estimate_index_cost_usd(100) is None


# ─── Normalization ───


def test_normalize_makes_cosine_a_dot_product():
    matrix = normalize(np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32))
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)


def test_normalize_leaves_a_zero_vector_alone():
    """A degenerate embedding should score zero, not become NaN."""
    out = normalize(np.zeros(8, dtype=np.float32))
    assert not np.isnan(out).any()


def test_blob_round_trip():
    vector = normalize(np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32))
    assert np.allclose(blob_to_vector(vector_to_blob(vector), 4), vector)


def test_blob_with_wrong_dimension_is_caught():
    blob = vector_to_blob(np.zeros(8, dtype=np.float32))
    with pytest.raises(EmbeddingError, match="different model"):
        blob_to_vector(blob, 4)


# ─── Storage and provenance ───


async def test_store_and_load_round_trip(store):
    hashes = ["a", "b", "c"]
    vectors = _vecs(3)
    assert await store.put_many(hashes, vectors) == 3

    matrix, found = await store.get_matrix(hashes)
    assert sorted(found) == hashes
    order = [found.index(h) for h in hashes]
    assert np.allclose(matrix[order], vectors, atol=1e-6)


async def test_reembedding_the_same_image_overwrites(store):
    """A retried batch must not duplicate rows."""
    await store.put_many(["a"], _vecs(1))
    await store.put_many(["a"], _vecs(2)[:1])
    _, found = await store.get_matrix(["a"])
    assert found == ["a"]


async def test_hash_and_vector_count_mismatch_refused(store):
    with pytest.raises(EmbeddingError, match="refusing to guess"):
        await store.put_many(["a", "b"], _vecs(3))


async def test_wrong_dimension_refused(store):
    with pytest.raises(EmbeddingError, match="4-dimensional"):
        await store.put_many(["a"], _vecs(1, dim=8))


async def test_coverage_reports_missing(store):
    await store.put_many(["a"], _vecs(1))
    coverage = await store.coverage(["a", "b", "c"])
    assert coverage.embedded == 1
    assert coverage.total == 3
    assert not coverage.complete
    assert set(coverage.missing_hashes) == {"b", "c"}


async def test_coverage_complete_when_everything_is_embedded(store):
    await store.put_many(["a", "b"], _vecs(2))
    coverage = await store.coverage(["a", "b"])
    assert coverage.complete
    assert coverage.describe()["complete"] is True


async def test_vectors_from_another_model_are_not_served(store):
    """The whole point: no silent mixing across embedding spaces."""
    other = VectorStore(store._db, model_key="other/embed-9", dim=4)
    await other.put_many(["a", "b"], _vecs(2))

    matrix, found = await store.get_matrix(["a", "b"])
    assert found == [], "vectors from another model must not be returned"
    assert matrix.shape == (0, 4)


async def test_coverage_distinguishes_stale_from_never_embedded(store):
    """A provider switch is re-embedding, not first-time work — say which."""
    other = VectorStore(store._db, model_key="other/embed-9", dim=4)
    await other.put_many(["a"], _vecs(1))

    coverage = await store.coverage(["a", "b"])
    assert coverage.embedded == 0
    assert set(coverage.stale_hashes) == {"a"}, "a was embedded, just by another model"
    assert "b" in coverage.missing_hashes and "b" not in coverage.stale_hashes
    assert coverage.describe()["embedded_by_another_model"] == 1


async def test_models_present_surfaces_a_half_migrated_corpus(store):
    other = VectorStore(store._db, model_key="other/embed-9", dim=4)
    await store.put_many(["a", "b"], _vecs(2))
    await other.put_many(["c"], _vecs(1))
    assert await store.models_present() == {"acme/embed-1": 2, "other/embed-9": 1}


async def test_empty_input_is_harmless(store):
    matrix, found = await store.get_matrix([])
    assert matrix.shape == (0, 4) and found == []
    assert (await store.coverage([])).total == 0


# ─── Query cache ───


def test_query_cache_hits_on_the_repeated_scene():
    cache = QueryVectorCache()
    vector = _vecs(1)[0]
    cache.put("m", "Cinematic entrance", vector)
    assert np.allclose(cache.get("m", "cinematic  ENTRANCE "), vector)
    assert cache.stats["hits"] == 1


def test_query_cache_misses_on_a_different_scene():
    cache = QueryVectorCache()
    cache.put("m", "forest", _vecs(1)[0])
    assert cache.get("m", "castle") is None


def test_query_cache_never_crosses_models():
    """A vector from another model is in another space — never serve it."""
    cache = QueryVectorCache()
    cache.put("model-a", "forest", _vecs(1)[0])
    assert cache.get("model-b", "forest") is None


def test_query_cache_evicts_least_recently_used():
    cache = QueryVectorCache(capacity=2)
    for name in ("a", "b"):
        cache.put("m", name, _vecs(1)[0])
    cache.get("m", "a")           # 'a' now more recent than 'b'
    cache.put("m", "c", _vecs(1)[0])
    assert cache.get("m", "b") is None
    assert cache.get("m", "a") is not None


def test_switching_models_drops_only_that_model():
    cache = QueryVectorCache()
    cache.put("model-a", "forest", _vecs(1)[0])
    cache.put("model-b", "forest", _vecs(1)[0])
    assert cache.invalidate_model("model-a") == 1
    assert cache.get("model-a", "forest") is None
    assert cache.get("model-b", "forest") is not None


def test_normalize_query_is_deliberately_timid():
    """Case and whitespace only — distinct descriptions must not collide."""
    assert normalize_query("  A  Forest ") == "a forest"
    assert normalize_query("a forest") != normalize_query("a castle")


# ─── Registry ───


def test_bundled_embedders_load_and_are_all_verified():
    from setwall.embedding import get_embedder_registry

    registry = get_embedder_registry(reload=True)
    assert registry.all()
    unverified = [p.key for p in registry.all() if not p.verified]
    assert not unverified, f"unverified embedder profiles: {unverified}"


def test_every_registered_embedder_has_a_shared_space():
    """A text-only model cannot serve this product at all."""
    from setwall.embedding import get_embedder_registry

    for profile in get_embedder_registry(reload=True).all():
        profile.require_shared_space()


def test_active_embedder_respects_the_env_override(monkeypatch):
    from setwall.embedding import get_embedder_registry

    registry = get_embedder_registry(reload=True)
    monkeypatch.setenv("EMBEDDING_MODEL", "google/multimodalembedding")
    assert registry.active().key == "google/multimodalembedding"


def test_active_embedder_falls_back_to_the_default(monkeypatch):
    from setwall.embedding import get_embedder_registry
    from setwall.embedding.registry import DEFAULT_EMBEDDER

    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    assert get_embedder_registry(reload=True).active().key == DEFAULT_EMBEDDER


def test_unknown_embedder_error_lists_options():
    from setwall.embedding import get_embedder_registry

    with pytest.raises(EmbeddingError, match="Registered:"):
        get_embedder_registry(reload=True).get("nope/nope")


def test_registry_reports_cheapest_and_widest_batch():
    from setwall.embedding import get_embedder_registry

    registry = get_embedder_registry(reload=True)
    assert registry.cheapest().cost_per_1k_images_usd <= 0.10
    assert registry.fastest_ingest().max_batch_images >= 96


def test_profile_missing_shared_space_flag_is_rejected(tmp_path):
    from setwall.embedding.registry import EmbedderRegistry

    bad = tmp_path / "e.toml"
    bad.write_text('[embedder."x/y"]\ndimensions = 512\n')
    with pytest.raises(EmbeddingError, match="shared_image_text_space"):
        EmbedderRegistry.load(bad)


# ─── Cohere adapter ───


def _cohere(**kw):
    from setwall.embedding import get_embedder_registry
    from setwall.embedding.adapters.cohere import CohereEmbedder

    profile = get_embedder_registry(reload=True).get("cohere/embed-v4")
    return CohereEmbedder(profile, **kw)


def test_cohere_uses_asymmetric_input_types():
    """Query and document embeddings are not interchangeable in this model."""
    from setwall.embedding.adapters.cohere import (
        INPUT_TYPE_DOCUMENT,
        INPUT_TYPE_QUERY,
    )

    embedder = _cohere()
    assert embedder._body(input_type=INPUT_TYPE_QUERY)["input_type"] == "search_query"
    assert embedder._body(input_type=INPUT_TYPE_DOCUMENT)["input_type"] == "search_document"
    assert INPUT_TYPE_QUERY != INPUT_TYPE_DOCUMENT


def test_cohere_matryoshka_truncation_changes_reported_dimensions():
    assert _cohere().dimensions == 1536
    assert _cohere(output_dimension=256).dimensions == 256
    assert _cohere(output_dimension=256)._body(input_type="search_query")["output_dimension"] == 256


def test_truncation_refused_on_a_model_that_lacks_it():
    from setwall.embedding import get_embedder_registry
    from setwall.embedding.adapters.cohere import CohereEmbedder

    profile = get_embedder_registry(reload=True).get("aws/nova-2-multimodal")
    with pytest.raises(EmbeddingError, match="does not support dimension truncation"):
        CohereEmbedder(profile, output_dimension=256)


async def test_empty_image_list_costs_nothing():
    out = await _cohere().embed_images([])
    assert out.shape == (0, 1536)


async def test_empty_query_refused():
    with pytest.raises(EmbeddingError, match="empty query"):
        await _cohere().embed_text("   ")


def test_oversized_image_points_at_the_size_variant_lever():
    from setwall.generation.transport import ImageRef

    ref = ImageRef(data=b"x" * (6 * 1024 * 1024), mime="image/jpeg")
    with pytest.raises(EmbeddingError, match="smaller Pinterest size variant"):
        _cohere()._data_uri(ref)


def test_cohere_requires_credentials(monkeypatch):
    from setwall.embedding.adapters import cohere

    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    with pytest.raises(EmbeddingError, match="COHERE_API_KEY"):
        cohere._api_key()


@pytest.mark.parametrize(
    "body,expected_rows",
    [
        ({"embeddings": {"float": [[0.1, 0.2], [0.3, 0.4]]}}, 2),
        ({"embeddings": [[0.1, 0.2]]}, 1),
    ],
)
def test_vector_extraction_tolerates_response_shapes(body, expected_rows):
    from setwall.embedding.adapters.cohere import _extract_vectors

    assert _extract_vectors(body).shape[0] == expected_rows


def test_vector_extraction_rejects_an_empty_response():
    from setwall.embedding.adapters.cohere import _extract_vectors

    with pytest.raises(EmbeddingError, match="no float embeddings"):
        _extract_vectors({"id": "abc"})
