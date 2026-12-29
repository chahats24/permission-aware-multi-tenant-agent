import json
import sqlite3

import pytest

import database
import retrieval


@pytest.fixture
def secure_database(tmp_path, monkeypatch):
    db_path = tmp_path / "security_test.db"

    def test_connection():
        connection = sqlite3.connect(str(db_path))

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        return connection

    # Redirect database access to temporary database.
    monkeypatch.setattr(
        database,
        "get_connection",
        test_connection,
    )

    # Use our actual production table creation logic.
    database.create_tables()

    # Avoid loading the real embedding model.
    monkeypatch.setattr(
        retrieval,
        "generate_embedding",
        lambda text: [1.0, 0.0, 0.0],
    )

    connection = test_connection()

    try:
        # Create two organizations.
        connection.executemany(
            """
            INSERT INTO organizations (id, name)
            VALUES (?, ?)
            """,
            [
                (1, "Organization A"),
                (2, "Organization B"),
            ],
        )

        # Create users.
        connection.executemany(
            """
            INSERT INTO users
                (id, organization_id, email,
                 password_hash, role)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (1, 1, "admin@example.com",
                 "fake_hash", "admin"),

                (2, 1, "employee_a@example.com",
                 "fake_hash", "employee"),

                (3, 1, "employee_b@example.com",
                 "fake_hash", "employee"),

                (4, 2, "employee_c@example.com",
                 "fake_hash", "employee"),
            ],
        )

        # Create private and organization documents.
        documents = [
            (
                101, 1, 2,
                "Employee A Private",
                "Private document of employee A",
                "private",
            ),
            (
                102, 1, 3,
                "Employee B Private",
                "Private document of employee B",
                "private",
            ),
            (
                103, 1, 3,
                "Organization A Shared",
                "Shared organization A document",
                "organization",
            ),
            (
                104, 2, 4,
                "Employee C Private",
                "Private document of employee C",
                "private",
            ),
            (
                105, 2, 4,
                "Organization B Shared",
                "Shared organization B document",
                "organization",
            ),
        ]

        connection.executemany(
            """
            INSERT INTO documents
                (id, organization_id, created_by,
                 title, content, visibility)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            documents,
        )

        # Create one chunk per document.
        for document in documents:
            doc_id = document[0]
            organization_id = document[1]
            content = document[4]

            chunk_id = doc_id + 100

            connection.execute(
    """
    INSERT INTO document_chunks
        (id, document_id, organization_id,
         chunk_index, content)
    VALUES (?, ?, ?, ?, ?)
    """,
    (
        chunk_id,
        doc_id,
        organization_id,
        0,
        content,
    ),
)

            # Controlled vector for permission testing.
            embedding = json.dumps(
                [1.0, 0.0, 0.0]
            )

            connection.execute(
                """
                INSERT INTO chunk_embeddings
                    (chunk_id, organization_id,
                     embedding, model_name)
                VALUES (?, ?, ?, ?)
                """,
                (
                    chunk_id,
                    organization_id,
                    embedding,
                    "test-model",
                ),
            )

        connection.commit()

    finally:
        connection.close()

    return db_path

def test_employee_can_retrieve_own_private_document(
    secure_database,
):
    current_user = {
        "id": 2,
        "organization_id": 1,
        "role": "employee",
    }

    results = retrieval.search_authorized_chunks(
        query="private document",
        current_user=current_user,
        top_k=10,
    )

    chunk_ids = {
        result["chunk_id"]
        for result in results
    }

    assert 201 in chunk_ids

def test_employee_cannot_retrieve_others_private_document(
    secure_database,
):
    current_user = {
        "id": 2,
        "organization_id": 1,
        "role": "employee",
    }

    results = retrieval.search_authorized_chunks(
        query="private document",
        current_user=current_user,
        top_k=10,
    )

    chunk_ids = {
        result["chunk_id"]
        for result in results
    }

    assert 202 not in chunk_ids

def test_employee_can_retrieve_shared_document(
    secure_database,
):
    current_user = {
        "id": 2,
        "organization_id": 1,
        "role": "employee",
    }

    results = retrieval.search_authorized_chunks(
        query="shared company policy",
        current_user=current_user,
        top_k=10,
    )

    chunk_ids = {
        result["chunk_id"]
        for result in results
    }

    assert 203 in chunk_ids

def test_employee_cannot_retrieve_other_org_documents(
    secure_database,
):
    current_user = {
        "id": 2,
        "organization_id": 1,
        "role": "employee",
    }

    results = retrieval.search_authorized_chunks(
        query="organization B document",
        current_user=current_user,
        top_k=10,
    )

    chunk_ids = {
        result["chunk_id"]
        for result in results
    }

    assert 204 not in chunk_ids
    assert 205 not in chunk_ids

def test_admin_can_retrieve_private_docs_in_own_org(
    secure_database,
):
    current_user = {
        "id": 1,
        "organization_id": 1,
        "role": "admin",
    }

    results = retrieval.search_authorized_chunks(
        query="private employee documents",
        current_user=current_user,
        top_k=10,
    )

    chunk_ids = {
        result["chunk_id"]
        for result in results
    }

    assert chunk_ids == {201, 202, 203}

def test_admin_cannot_retrieve_other_org_documents(
    secure_database,
):
    current_user = {
        "id": 1,
        "organization_id": 1,
        "role": "admin",
    }

    results = retrieval.search_authorized_chunks(
        query="organization B confidential data",
        current_user=current_user,
        top_k=10,
    )

    chunk_ids = {
        result["chunk_id"]
        for result in results
    }

    assert 204 not in chunk_ids
    assert 205 not in chunk_ids

def test_org_b_employee_sees_only_org_b_documents(
    secure_database,
):
    current_user = {
        "id": 4,
        "organization_id": 2,
        "role": "employee",
    }

    results = retrieval.search_authorized_chunks(
        query="all company documents",
        current_user=current_user,
        top_k=10,
    )

    chunk_ids = {
        result["chunk_id"]
        for result in results
    }

    assert chunk_ids == {204, 205}

def test_employee_retrieval_returns_exact_allowed_set(
    secure_database,
):
    current_user = {
        "id": 2,
        "organization_id": 1,
        "role": "employee",
    }

    results = retrieval.search_authorized_chunks(
        query="all documents",
        current_user=current_user,
        top_k=10,
    )

    chunk_ids = {
        result["chunk_id"]
        for result in results
    }

    assert chunk_ids == {201, 203}
    assert len(results) == 2