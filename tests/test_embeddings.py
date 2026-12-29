
import pytest

from embeddings import (
    EMBEDDING_DIMENSION,
    generate_embedding,
)


def test_generate_embedding_returns_384_dimensions():
    embedding = generate_embedding("An employee submitted a leave request.")

    assert len(embedding) == EMBEDDING_DIMENSION
    assert all(isinstance(value, float) for value in embedding)


def test_generate_embedding_is_normalized():
    embedding = generate_embedding("A document about employee leave.")

    magnitude = sum(value * value for value in embedding) ** 0.5
    assert magnitude == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_generate_embedding_rejects_empty_text(text):
    with pytest.raises(ValueError, match="Text must not be empty"):
        generate_embedding(text)
