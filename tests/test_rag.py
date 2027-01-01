import pytest
import json
import rag_service


@pytest.fixture
def current_user():

    return {
        "id": 5,
        "organization_id": 1,
        "email": "employee@example.com",
        "role": "employee",
    }


@pytest.fixture
def sample_chunks():

    return [
        {
            "document_id": 4,
            "chunk_id": 10,
            "chunk_index": 0,
            "content": (
                "Employees receive 24 paid "
                "leave days every year."
            ),
            "similarity": 0.85,
        },
        {
            "document_id": 4,
            "chunk_id": 11,
            "chunk_index": 1,
            "content": (
                "Employees can work remotely "
                "three days per week."
            ),
            "similarity": 0.72,
        },
    ]


# ---------------------------------
# 1. Context builder formats chunks
# ---------------------------------

def test_build_context_formats_chunks(sample_chunks):

    context = rag_service.build_context(
        sample_chunks
    )

    assert"[Chunk ID: 10, Document ID: 4, Chunk Index: 0]" in context
    assert "[Chunk ID: 11, Document ID: 4, Chunk Index: 1]" in context
    assert "24 paid leave days" in context
    assert "work remotely" in context


# ---------------------------------
# 2. Empty chunks produce no context
# ---------------------------------

def test_build_context_empty_chunks():

    context = rag_service.build_context([])

    assert context == ""


# ---------------------------------
# 3. Successful RAG response
# ---------------------------------

def test_answer_question_success(
    monkeypatch,
    current_user,
    sample_chunks,
):

    def fake_search(query, current_user, top_k):
        return sample_chunks

    def fake_llm(question, context):
        return json.dumps({
            "answer": (
                "Employees receive 24 paid "
                "leave days."
            ),
            "cited_chunk_ids": [10],
        })

    monkeypatch.setattr(
        rag_service,
        "search_authorized_chunks",
        fake_search,
    )

    monkeypatch.setattr(
        rag_service,
        "generate_answer",
        fake_llm,
    )

    result = rag_service.answer_question(
        question="How many leave days?",
        current_user=current_user,
    )

    assert result["question"] == "How many leave days?"

    assert "24 paid leave days" in result["answer"]

    assert len(result["sources"]) == 1

    assert result["sources"] == [
        {
            "chunk_id": 10,
            "document_id": 4,
            "chunk_index": 0,
        }
    ]


# ---------------------------------
# 4. No chunks means no LLM call
# ---------------------------------

def test_no_chunks_skips_llm(
    monkeypatch,
    current_user,
):

    llm_calls = []

    def fake_search(query, current_user, top_k):
        return []

    def fake_llm(question, context):
        llm_calls.append(True)
        return "This should never be returned."

    monkeypatch.setattr(
        rag_service,
        "search_authorized_chunks",
        fake_search,
    )

    monkeypatch.setattr(
        rag_service,
        "generate_answer",
        fake_llm,
    )

    result = rag_service.answer_question(
        question="What is the CEO's salary?",
        current_user=current_user,
    )

    assert result["sources"] == []
    assert "could not find" in result["answer"]
    assert llm_calls == []


# ---------------------------------
# 5. Empty question is rejected
# ---------------------------------

def test_empty_question_rejected(current_user):

    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):

        rag_service.answer_question(
            question="",
            current_user=current_user,
        )


# ---------------------------------
# 6. Whitespace question is rejected
# ---------------------------------

def test_whitespace_question_rejected(current_user):

    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):

        rag_service.answer_question(
            question="     ",
            current_user=current_user,
        )


# ---------------------------------
# 7. Correct user reaches retrieval
# ---------------------------------

def test_current_user_passed_to_retrieval(
    monkeypatch,
    current_user,
):

    captured = {}

    def fake_search(query, current_user, top_k):

        captured["query"] = query
        captured["current_user"] = current_user
        captured["top_k"] = top_k

        return []

    monkeypatch.setattr(
        rag_service,
        "search_authorized_chunks",
        fake_search,
    )

    rag_service.answer_question(
        question="  Leave policy?  ",
        current_user=current_user,
        top_k=5,
    )

    assert captured["query"] == "Leave policy?"
    assert captured["current_user"] == current_user
    assert captured["top_k"] == 5


# ---------------------------------
# 8. Correct context reaches the LLM
# ---------------------------------

def test_authorized_context_passed_to_llm(
    monkeypatch,
    current_user,
    sample_chunks,
):

    captured = {}

    def fake_search(query, current_user, top_k):
        return sample_chunks

    def fake_llm(question, context):

        captured["question"] = question
        captured["context"] = context

        return json.dumps({
            "answer": "Employees receive 24 paid leave days.",
            "cited_chunk_ids": [10],
        })

    monkeypatch.setattr(
        rag_service,
        "search_authorized_chunks",
        fake_search,
    )

    monkeypatch.setattr(
        rag_service,
        "generate_answer",
        fake_llm,
    )

    rag_service.answer_question(
        question="Leave policy?",
        current_user=current_user,
    )

    assert captured["question"] == "Leave policy?"

    assert "24 paid leave days" in captured["context"]

    assert (
        "[Chunk ID: 10, Document ID: 4, Chunk Index: 0]"
        in captured["context"]
    )

    assert "work remotely" in captured["context"]


# ---------------------------------
# 9. Correct source metadata
# ---------------------------------

def test_correct_sources_returned(
    monkeypatch,
    current_user,
    sample_chunks,
):

    monkeypatch.setattr(
        rag_service,
        "search_authorized_chunks",
        lambda **kwargs: sample_chunks,
    )

    monkeypatch.setattr(
        rag_service,
        "generate_answer",
        lambda **kwargs: json.dumps({
            "answer": (
                "Employees receive 24 paid leave days "
                "and can work remotely three days per week."
            ),
            "cited_chunk_ids": [10, 11],
        }),
    )

    result = rag_service.answer_question(
        question="What are the leave and remote work policies?",
        current_user=current_user,
    )

    assert result["sources"] == [
        {
            "chunk_id": 10,
            "document_id": 4,
            "chunk_index": 0,
        },
        {
            "chunk_id": 11,
            "document_id": 4,
            "chunk_index": 1,
        },
    ]


# ---------------------------------
# 10. Embeddings not exposed
# ---------------------------------

def test_embeddings_not_in_llm_context(
    monkeypatch,
    current_user,
):

    chunks = [
        {
            "document_id": 4,
            "chunk_id": 10,
            "chunk_index": 0,
            "content": "Employees receive leave.",
            "similarity": 0.85,
            "embedding": [0.12345, 0.98765],
        }
    ]

    captured = {}

    def fake_search(query, current_user, top_k):
        return chunks

    def fake_llm(question, context):

        captured["context"] = context
        return "Test answer."

    monkeypatch.setattr(
        rag_service,
        "search_authorized_chunks",
        fake_search,
    )

    monkeypatch.setattr(
        rag_service,
        "generate_answer",
        fake_llm,
    )

    rag_service.answer_question(
        question="Leave policy?",
        current_user=current_user,
    )

    assert "Employees receive leave." in captured["context"]
    assert "0.12345" not in captured["context"]
    assert "0.98765" not in captured["context"]