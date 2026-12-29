
import json

import database
import pytest


@pytest.fixture
def retrieval_test_db(tmp_path, monkeypatch):
    test_db = tmp_path / "test_retrieval.db"
    monkeypatch.setattr(database, "DATABASE_NAME", str(test_db))
    database.create_tables()

    connection = database.get_connection()

    try:
        connection.execute(
            "INSERT INTO organizations (id, name) VALUES (1, 'Org One')"
        )
        connection.execute(
            "INSERT INTO organizations (id, name) VALUES (2, 'Org Two')"
        )

        connection.executemany(
            """
            INSERT INTO users
                (id, organization_id, email, password_hash, role)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (1, 1, "employee.a@test.local", "hash", "employee"),
                (2, 1, "employee.b@test.local", "hash", "employee"),
                (3, 2, "employee.c@test.local", "hash", "employee"),
                (4, 1, "admin@test.local", "hash", "admin"),
            ],
        )

        connection.executemany(
            """
            INSERT INTO documents
                (id, organization_id, created_by, title, content, visibility)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (1, 1, 1, "Private A", "Employee A content", "private"),
                (2, 1, 1, "Shared A", "Shared content", "organization"),
                (3, 2, 3, "Private C", "Organization two content", "private"),
            ],
        )

        connection.executemany(
            """
            INSERT INTO document_chunks
                (id, document_id, organization_id, chunk_index, content)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (1, 1, 1, 0, "Employee A content"),
                (2, 2, 1, 0, "Shared content"),
                (3, 3, 2, 0, "Organization two content"),
            ],
        )

        embedding = json.dumps([1.0] + [0.0] * 383)

        connection.executemany(
            """
            INSERT INTO chunk_embeddings
                (chunk_id, organization_id, embedding, model_name)
            VALUES (?, ?, ?, ?)
            """,
            [
                (1, 1, embedding, "test-model"),
                (2, 1, embedding, "test-model"),
                (3, 2, embedding, "test-model"),
            ],
        )

        connection.commit()

    finally:
        connection.close()


def test_employee_retrieves_own_and_shared_chunks(retrieval_test_db):
    user = {
        "id": 1,
        "organization_id": 1,
        "role": "employee",
    }

    results = database.get_authorized_chunk_embeddings(user)

    assert {row["chunk_id"] for row in results} == {1, 2}


def test_employee_cannot_retrieve_another_organizations_chunks(
    retrieval_test_db,
):
    user = {
        "id": 3,
        "organization_id": 2,
        "role": "employee",
    }

    results = database.get_authorized_chunk_embeddings(user)

    assert {row["chunk_id"] for row in results} == {3}


def test_admin_retrieves_all_chunks_in_own_organization(
    retrieval_test_db,
):
    user = {
        "id": 4,
        "organization_id": 1,
        "role": "admin",
    }

    results = database.get_authorized_chunk_embeddings(user)

    assert {row["chunk_id"] for row in results} == {1, 2}
