import json

import pytest
import rag_service


@pytest.fixture
def sample_chunks():
    return [
        {
            "chunk_id": 201,
            "document_id": 4,
            "chunk_index": 0,
            "content": (
                "Employees receive 24 paid leave days."
            ),
        },
        {
            "chunk_id": 202,
            "document_id": 7,
            "chunk_index": 0,
            "content": (
                "Employees receive health insurance."
            ),
        },
        {
            "chunk_id": 203,
            "document_id": 9,
            "chunk_index": 1,
            "content": (
                "Employees may work remotely."
            ),
        },
    ]


@pytest.fixture
def mock_rag(monkeypatch, sample_chunks):
    def fake_search(query, current_user, top_k):
        return sample_chunks

    monkeypatch.setattr(
        rag_service,
        "search_authorized_chunks",
        fake_search,
    )

    return sample_chunks


def run_with_response(monkeypatch, response):
    monkeypatch.setattr(
        rag_service,
        "generate_answer",
        lambda question, context: response,
    )

    return rag_service.answer_question(
        question="How many paid leave days are available?",
        current_user={
            "id": 5,
            "organization_id": 1,
            "role": "employee",
        },
        top_k=3,
    )


def make_response(answer, citations):
    return json.dumps({
        "answer": answer,
        "cited_chunk_ids": citations,
    })


def test_valid_single_citation(
    monkeypatch,
    mock_rag,
):
    response = make_response(
        "Employees receive 24 paid leave days.",
        [201],
    )

    result = run_with_response(
        monkeypatch,
        response,
    )

    assert result["answer"] == (
        "Employees receive 24 paid leave days."
    )

    assert result["sources"] == [
        {
            "chunk_id": 201,
            "document_id": 4,
            "chunk_index": 0,
        }
    ]


def test_valid_multiple_citations(
    monkeypatch,
    mock_rag,
):
    response = make_response(
        "Employees receive leave and insurance.",
        [201, 202],
    )

    result = run_with_response(
        monkeypatch,
        response,
    )

    assert len(result["sources"]) == 2

    assert {
        source["chunk_id"]
        for source in result["sources"]
    } == {201, 202}


def test_invented_chunk_id_is_rejected(
    monkeypatch,
    mock_rag,
):
    response = make_response(
        "Employees receive 24 paid leave days.",
        [999],
    )

    result = run_with_response(
        monkeypatch,
        response,
    )

    assert result["answer"] == (
        rag_service.REFUSAL_MESSAGE
    )

    assert result["sources"] == []


def test_partially_invalid_citations_are_rejected(
    monkeypatch,
    mock_rag,
):
    response = make_response(
        "Employees receive 24 paid leave days.",
        [201, 999],
    )

    result = run_with_response(
        monkeypatch,
        response,
    )

    assert result["answer"] == (
        rag_service.REFUSAL_MESSAGE
    )

    assert result["sources"] == []


def test_duplicate_citations_are_removed(
    monkeypatch,
    mock_rag,
):
    response = make_response(
        "Employees receive 24 paid leave days.",
        [201, 201, 201],
    )

    result = run_with_response(
        monkeypatch,
        response,
    )

    assert len(result["sources"]) == 1

    assert result["sources"][0]["chunk_id"] == 201


def test_invalid_json_is_rejected(
    monkeypatch,
    mock_rag,
):
    result = run_with_response(
        monkeypatch,
        "This is not valid JSON",
    )

    assert result["answer"] == (
        rag_service.REFUSAL_MESSAGE
    )

    assert result["sources"] == []


def test_missing_citations_are_rejected(
    monkeypatch,
    mock_rag,
):
    response = make_response(
        "Employees receive 24 paid leave days.",
        [],
    )

    result = run_with_response(
        monkeypatch,
        response,
    )

    assert result["answer"] == (
        rag_service.REFUSAL_MESSAGE
    )

    assert result["sources"] == []


def test_standard_refusal_has_no_sources(
    monkeypatch,
    mock_rag,
):
    response = make_response(
        rag_service.REFUSAL_MESSAGE,
        [],
    )

    result = run_with_response(
        monkeypatch,
        response,
    )

    assert result["answer"] == (
        rag_service.REFUSAL_MESSAGE
    )

    assert result["sources"] == []


def test_unretrieved_chunk_cannot_be_cited(
    monkeypatch,
    mock_rag,
):
    # Assume chunk 999 belongs to a restricted
    # document and was never retrieved.

    response = make_response(
        "Confidential salary is 90000.",
        [999],
    )

    result = run_with_response(
        monkeypatch,
        response,
    )

    assert result["answer"] == (
        rag_service.REFUSAL_MESSAGE
    )

    assert result["sources"] == []


def test_context_contains_verifiable_chunk_ids(
    sample_chunks,
):
    context = rag_service.build_context(
        sample_chunks
    )

    assert (
        "[Chunk ID: 201, Document ID: 4, "
        "Chunk Index: 0]"
    ) in context

    assert (
        "[Chunk ID: 202, Document ID: 7, "
        "Chunk Index: 0]"
    ) in context

    assert (
        "[Chunk ID: 203, Document ID: 9, "
        "Chunk Index: 1]"
    ) in context

def test_missing_answer_returns_refusal(
    mock_rag,
    monkeypatch,
):

    user = {
        "id": 5,
        "organization_id": 1,
        "role": "employee",
    }

    monkeypatch.setattr(
        rag_service,
        "generate_answer",
        lambda **kwargs: json.dumps({
            "cited_chunk_ids": [10],
        }),
    )

    result = rag_service.answer_question(
        question="What is the leave policy?",
        current_user=user,
    )

    assert result["answer"] == (
        "I could not find the answer "
        "in the available documents."
    )

    assert result["sources"] == []