import numpy as np

from embeddings import generate_embedding
from database import get_authorized_chunk_embeddings
MIN_SIMILARITY = 0.35

def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    if len(vector_a) != len(vector_b):
        raise ValueError("Embedding dimensions must match.")

    a = np.asarray(vector_a, dtype=np.float32)
    b = np.asarray(vector_b, dtype=np.float32)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Embedding vectors must not be zero vectors.")

    return float(np.dot(a, b) / (norm_a * norm_b))


def rank_chunks(
    query: str,
    chunks: list[dict],
    top_k: int = 3,
) -> list[dict]:
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    query_embedding = generate_embedding(query)

    ranked_chunks = []

    for chunk in chunks:
        similarity = cosine_similarity(
            query_embedding,
            chunk["embedding"],
        )

        ranked_chunks.append({
            **chunk,
            "similarity": similarity,
        })

    ranked_chunks.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return ranked_chunks[:top_k]




def search_authorized_chunks(
    query: str,
    current_user: dict,
    top_k: int = 3,
) -> list[dict]:

    if not query or not query.strip():
        raise ValueError("Query must not be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    authorized_chunks = get_authorized_chunk_embeddings(
        current_user
    )

    if not authorized_chunks:
        return []

    ranked_chunks = rank_chunks(
        query,
        authorized_chunks,
        len(authorized_chunks)
    )

    relevant_chunks = [
        chunk
        for chunk in ranked_chunks
        if chunk["similarity"] >= MIN_SIMILARITY
    ]

    return relevant_chunks[:top_k]