
from functools import lru_cache

from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load the model once and reuse it."""
    return SentenceTransformer(MODEL_NAME, device="cpu")


def generate_embedding(text: str) -> list[float]:
    """Convert a single text into a normalized embedding vector."""
    if not text or not text.strip():
        raise ValueError("Text must not be empty.")

    model = get_embedding_model()

    embedding = model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    if embedding.shape != (EMBEDDING_DIMENSION,):
        raise RuntimeError("Unexpected embedding dimensions.")

    return embedding.tolist()
