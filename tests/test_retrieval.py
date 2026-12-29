import pytest
import retrieval


def test_cosine_similarity_identical_vectors():
    assert retrieval.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors():
    assert retrieval.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_cosine_similarity_mismatched_dimensions():
    with pytest.raises(ValueError):
        retrieval.cosine_similarity([1, 0], [1, 0, 1])


def test_cosine_similarity_zero_vector():
    with pytest.raises(ValueError):
        retrieval.cosine_similarity([0, 0], [1, 0])


def test_rank_chunks_orders_by_similarity(monkeypatch):
    monkeypatch.setattr(
        retrieval,
        "generate_embedding",
        lambda query: [1.0, 0.0],
    )

    chunks = [
        {"content": "Unrelated content", "embedding": [0.0, 1.0]},
        {"content": "Relevant content", "embedding": [1.0, 0.0]},
    ]

    results = retrieval.rank_chunks("test query", chunks)

    assert results[0]["content"] == "Relevant content"
    assert results[0]["similarity"] == pytest.approx(1.0)


def test_rank_chunks_respects_top_k(monkeypatch):
    monkeypatch.setattr(
        retrieval,
        "generate_embedding",
        lambda query: [1.0, 0.0],
    )

    chunks = [
        {"content": "First", "embedding": [1.0, 0.0]},
        {"content": "Second", "embedding": [0.0, 1.0]},
        {"content": "Third", "embedding": [-1.0, 0.0]},
    ]

    results = retrieval.rank_chunks("test query", chunks, top_k=2)

    assert len(results) == 2


def test_rank_chunks_rejects_empty_query():
    with pytest.raises(ValueError):
        retrieval.rank_chunks("", [])


def test_rank_chunks_rejects_invalid_top_k():
    with pytest.raises(ValueError):
        retrieval.rank_chunks("test query", [], top_k=0)