from retrieval import search_authorized_chunks
from llm_service import generate_answer
import json

REFUSAL_MESSAGE = (
    "I could not find the answer "
    "in the available documents."
)

def build_context(chunks: list[dict]) -> str:
    if not chunks:
        return ""

    context_parts = []

    for chunk in chunks:
        source_label = (
            f"[Chunk ID: {chunk['chunk_id']}, "
            f"Document ID: {chunk['document_id']}, "
            f"Chunk Index: {chunk['chunk_index']}]"
        )

        context_parts.append(
            f"{source_label}\n{chunk['content']}"
        )

    return "\n\n".join(context_parts)

def parse_llm_response(response: str) -> dict:
    try:
        data = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return {
            "answer": REFUSAL_MESSAGE,
            "cited_chunk_ids": [],
        }

    if not isinstance(data, dict):
        return {
            "answer": REFUSAL_MESSAGE,
            "cited_chunk_ids": [],
        }

    answer = data.get("answer")
    cited_chunk_ids = data.get("cited_chunk_ids")

    if not isinstance(answer, str) or not answer.strip():
        return {
            "answer": REFUSAL_MESSAGE,
            "cited_chunk_ids": [],
        }

    if not isinstance(cited_chunk_ids, list):
        return {
            "answer": REFUSAL_MESSAGE,
            "cited_chunk_ids": [],
        }

    if not all(
        type(chunk_id) is int and chunk_id > 0
        for chunk_id in cited_chunk_ids
    ):
        return {
            "answer": REFUSAL_MESSAGE,
            "cited_chunk_ids": [],
        }

    return {
        "answer": answer.strip(),
        "cited_chunk_ids": cited_chunk_ids,
    }

def validate_citations(
    cited_chunk_ids: list[int],
    chunks: list[dict],
) -> list[dict] | None:

    chunks_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    if not cited_chunk_ids:
        return None

    if not all(
        chunk_id in chunks_by_id
        for chunk_id in cited_chunk_ids
    ):
        return None

    unique_chunk_ids = list(
        dict.fromkeys(cited_chunk_ids)
    )

    return [
        chunks_by_id[chunk_id]
        for chunk_id in unique_chunk_ids
    ]

def answer_question(
    question: str,
    current_user: dict,
    top_k: int = 3,
) -> dict:

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    chunks = search_authorized_chunks(
        query=question,
        current_user=current_user,
        top_k=top_k,
    )

    if not chunks:
        return {
            "question": question,
            "answer": REFUSAL_MESSAGE,
            "sources": [],
        }

    context = build_context(chunks)

    raw_response = generate_answer(
        question=question,
        context=context,
    )

    parsed_response = parse_llm_response(
        raw_response
    )

    answer = parsed_response["answer"]
    cited_chunk_ids = parsed_response[
        "cited_chunk_ids"
    ]

    if answer == REFUSAL_MESSAGE:
        return {
            "question": question,
            "answer": REFUSAL_MESSAGE,
            "sources": [],
        }

    validated_chunks = validate_citations(
        cited_chunk_ids,
        chunks,
    )

    if validated_chunks is None:
        return {
            "question": question,
            "answer": REFUSAL_MESSAGE,
            "sources": [],
        }

    sources = [
        {
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "chunk_index": chunk["chunk_index"],
        }
        for chunk in validated_chunks
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }