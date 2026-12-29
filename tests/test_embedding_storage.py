
import json

import numpy as np
import pytest

import database


@pytest.fixture
def embedding_test_db(tmp_path, monkeypatch):
    test_db = tmp_path / "test_embeddings.db"
    monkeypatch.setattr(database, "DATABASE_NAME", str(test_db))
    database.create_tables()

    connection = database.get_connection()

    try:
        connection.execute(
            "INSERT INTO organizations (id, name) VALUES (1, 'Test Org')"
        )
        connection.execute(
    "INSERT INTO organizations (id, name) VALUES (2, 'Test Org Two')"
)
        connection.execute(
            """
            INSERT INTO users
                (id, organization_id, email, password_hash, role)
            VALUES (1, 1, 'employee@test.local', 'test-hash', 'employee')
            """
        )
        connection.execute(
            """
            INSERT INTO documents
                (id, organization_id, created_by, title, content)
            VALUES (1, 1, 1, 'Test Document', 'Sample document content.')
            """
        )
        connection.execute(
            """
            INSERT INTO document_chunks
                (document_id, organization_id, chunk_index, content)
            VALUES (1, 1, 0, 'Sample document content.')
            """
        )
        connection.commit()
    finally:
        connection.close()

    return test_db


class FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        return np.tile(
            np.array([1.0] + [0.0] * 383),
            (len(texts), 1),
        )


@pytest.fixture
def mock_embedding_model(monkeypatch):
    monkeypatch.setattr(
        database,
        "get_embedding_model",
        lambda: FakeEmbeddingModel(),
    )


def test_save_document_embeddings(embedding_test_db, mock_embedding_model):
    count = database.save_document_embeddings(1)

    connection = database.get_connection()
    try:
        row = connection.execute(
            "SELECT * FROM chunk_embeddings WHERE chunk_id = 1"
        ).fetchone()
    finally:
        connection.close()

    vector = json.loads(row["embedding"])

    assert count == 1
    assert len(vector) == 384
    assert vector[0] == 1.0
    assert row["organization_id"] == 1


def test_saving_embeddings_again_does_not_create_duplicates(
    embedding_test_db, mock_embedding_model
):
    first_count = database.save_document_embeddings(1)
    second_count = database.save_document_embeddings(1)

    connection = database.get_connection()
    try:
        count = connection.execute(
            "SELECT COUNT(*) FROM chunk_embeddings"
        ).fetchone()[0]
    finally:
        connection.close()

    assert first_count == second_count == 1
    assert count == 1


def test_document_without_chunks_returns_zero(embedding_test_db):
    connection = database.get_connection()
    try:
        connection.execute(
            """
            INSERT INTO documents
                (id, organization_id, created_by, title, content)
            VALUES (2, 1, 1, 'Empty Chunk Document', 'Some content')
            """
        )
        connection.commit()
    finally:
        connection.close()

    assert database.save_document_embeddings(2) == 0


def test_missing_document_raises_error(embedding_test_db):
    with pytest.raises(ValueError, match="Document not found"):
        database.save_document_embeddings(999)



def test_save_embeddings_rejects_mismatched_organization(
    embedding_test_db, mock_embedding_model
):
    connection = database.get_connection()

    try:
        connection.execute(
            "UPDATE document_chunks SET organization_id = 2 WHERE id = 1"
        )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(
        ValueError,
        match="Chunk organization does not match its document",
    ):
        database.save_document_embeddings(1)


def test_mismatched_organization_does_not_save_embeddings(
    embedding_test_db, mock_embedding_model
):
    connection = database.get_connection()

    try:
        connection.execute(
            "UPDATE document_chunks SET organization_id = 2 WHERE id = 1"
        )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(ValueError):
        database.save_document_embeddings(1)

    connection = database.get_connection()

    try:
        count = connection.execute(
            "SELECT COUNT(*) FROM chunk_embeddings"
        ).fetchone()[0]
    finally:
        connection.close()

    assert count == 0
