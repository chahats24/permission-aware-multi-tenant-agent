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

def test_search_filters_low_similarity_chunks(monkeypatch):
    authorized_chunks = [
        {
            "chunk_id": 1,
            "document_id": 10,
            "chunk_index": 0,
            "content": "Relevant policy",
            "embedding": [1.0, 0.0],
        },
        {
            "chunk_id": 2,
            "document_id": 11,
            "chunk_index": 0,
            "content": "Unrelated text",
            "embedding": [0.0, 1.0],
        },
    ]

    monkeypatch.setattr(
        retrieval,
        "get_authorized_chunk_embeddings",
        lambda current_user: authorized_chunks,
    )

    monkeypatch.setattr(
        retrieval,
        "generate_embedding",
        lambda query: [1.0, 0.0],
    )

    results = retrieval.search_authorized_chunks(
        query="policy question",
        current_user={"id": 1},
        top_k=3,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == 1


def test_search_returns_empty_when_no_relevant_chunks(monkeypatch):
    authorized_chunks = [
        {
            "chunk_id": 1,
            "document_id": 10,
            "chunk_index": 0,
            "content": "Unrelated text",
            "embedding": [0.0, 1.0],
        }
    ]

    monkeypatch.setattr(
        retrieval,
        "get_authorized_chunk_embeddings",
        lambda current_user: authorized_chunks,
    )

    monkeypatch.setattr(
        retrieval,
        "generate_embedding",
        lambda query: [1.0, 0.0],
    )

    results = retrieval.search_authorized_chunks(
        query="salary question",
        current_user={"id": 1},
        top_k=3,
    )

    assert results == []


def test_similarity_threshold_boundary(monkeypatch):
    threshold = retrieval.MIN_SIMILARITY

    chunk = {
        "chunk_id": 1,
        "document_id": 10,
        "chunk_index": 0,
        "content": "Boundary chunk",
        "embedding": [1.0, 0.0],
        "similarity": threshold,
    }

    monkeypatch.setattr(
        retrieval,
        "get_authorized_chunk_embeddings",
        lambda current_user: [chunk],
    )

    monkeypatch.setattr(
        retrieval,
        "rank_chunks",
        lambda query, chunks, top_k: [chunk],
    )

    results = retrieval.search_authorized_chunks(
        query="test",
        current_user={"id": 1},
        top_k=3,
    )

    assert len(results) == 1
    assert results[0]["similarity"] == threshold