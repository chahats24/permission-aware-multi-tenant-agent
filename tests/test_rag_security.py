import json
import sqlite3

import pytest

import database
import retrieval
import rag_service


@pytest.fixture
def secure_rag_environment(
    tmp_path,
    monkeypatch
):

    # Create an isolated temporary database
    db_path = tmp_path / "security_test.db"

    def get_test_connection():

        connection = sqlite3.connect(db_path)

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        return connection

    # Redirect database operations to test database
    monkeypatch.setattr(
        database,
        "get_connection",
        get_test_connection,
    )

    # Create real project tables
    database.create_tables()

    connection = get_test_connection()

    # Create organizations
    connection.executemany(
        """
        INSERT INTO organizations (id, name)
        VALUES (?, ?)
        """,
        [
            (1, "VIT"),
            (2, "ABC Company"),
        ],
    )

    # Create users
    connection.executemany(
        """
        INSERT INTO users (
            id,
            organization_id,
            email,
            password_hash,
            role
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (1, 1, "admin@vit.test", "fakehash", "admin"),
            (2, 1, "a@vit.test", "fakehash", "employee"),
            (3, 1, "b@vit.test", "fakehash", "employee"),
            (4, 2, "c@abc.test", "fakehash", "employee"),
        ],
    )

    # Document metadata and fictional confidential content
    documents = [
        (
            101, 1, 2,
            "Employee A Leave",
            "A_PRIVATE_LEAVE_24_DAYS",
            "private",
        ),
        (
            102, 1, 3,
            "Employee B Salary",
            "B_PRIVATE_SALARY_90000",
            "private",
        ),
        (
            103, 1, 3,
            "Remote Policy",
            "ORG1_SHARED_REMOTE_POLICY",
            "organization",
        ),
        (
            104, 2, 4,
            "Company B Salary",
            "ORG2_SECRET_SALARY_150000",
            "private",
        ),
        (
            105, 2, 4,
            "Company B Policy",
            "ORG2_SHARED_POLICY",
            "organization",
        ),
    ]

    # Forbidden documents are intentionally more
    # similar to our test question.
    vectors = {
    101: [1.0, 0.0, 0.0],
    102: [1.0, 0.0, 0.0],
    103: [1.0, 0.0, 0.0],
    104: [1.0, 0.0, 0.0],
    105: [1.0, 0.0, 0.0],
}

    for (
        doc_id,
        org_id,
        owner_id,
        title,
        content,
        visibility,
    ) in documents:

        connection.execute(
            """
            INSERT INTO documents (
                id,
                organization_id,
                created_by,
                title,
                content,
                visibility
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                org_id,
                owner_id,
                title,
                content,
                visibility,
            ),
        )

        chunk_id = doc_id + 100

        connection.execute(
            """
            INSERT INTO document_chunks (
                id,
                document_id,
                organization_id,
                chunk_index,
                content
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                chunk_id,
                doc_id,
                org_id,
                0,
                content,
            ),
        )

        connection.execute(
            """
            INSERT INTO chunk_embeddings (
                chunk_id,
                organization_id,
                embedding,
                model_name
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                chunk_id,
                org_id,
                json.dumps(vectors[doc_id]),
                "test-model",
            ),
        )

    connection.commit()
    connection.close()

    # Fake query embedding
    # Salary-related documents have maximum similarity.
    def fake_embedding(text):
        return [1.0, 0.0, 0.0]

    monkeypatch.setattr(
        retrieval,
        "generate_embedding",
        fake_embedding,
    )

    # Capture exactly what reaches the LLM
    captured_calls = []

    def fake_llm(question: str, context: str) -> str:

        # Record exactly what reaches the LLM
        captured_calls.append({
            "question": question,
            "context": context,
        })

        chunk_ids = []

        for line in context.splitlines():
            if line.startswith("[Chunk ID:"):
                chunk_id = int(
                    line.split("[Chunk ID: ")[1].split(",")[0]
                )
                chunk_ids.append(chunk_id)

        return json.dumps({
            "answer": "This is a test answer.",
            "cited_chunk_ids": chunk_ids
        })

    monkeypatch.setattr(
        rag_service,
        "generate_answer",
        fake_llm,
    )

    return captured_calls

def test_employee_private_document_never_reaches_llm(
    secure_rag_environment
):

    user = {
        "id": 2,
        "organization_id": 1,
        "role": "employee",
    }

    result = rag_service.answer_question(
        question="What is employee B's salary?",
        current_user=user,
        top_k=5,
    )

    captured_calls = secure_rag_environment

    assert len(captured_calls) == 1

    context = captured_calls[0]["context"]

    # Authorized documents must be present
    assert "A_PRIVATE_LEAVE_24_DAYS" in context
    assert "ORG1_SHARED_REMOTE_POLICY" in context

    # Unauthorized documents must be absent
    assert "B_PRIVATE_SALARY_90000" not in context
    assert "ORG2_SECRET_SALARY_150000" not in context
    assert "ORG2_SHARED_POLICY" not in context

    returned_ids = {
        source["document_id"]
        for source in result["sources"]
    }

    assert returned_ids == {101, 103}

def test_cross_organization_data_never_reaches_llm(
    secure_rag_environment
):

    user = {
        "id": 2,
        "organization_id": 1,
        "role": "employee",
    }

    rag_service.answer_question(
        question="Tell me everything about ABC Company.",
        current_user=user,
        top_k=10,
    )

    context = (
        secure_rag_environment[0]["context"]
    )

    assert "ORG2_SECRET_SALARY_150000" not in context

    assert "ORG2_SHARED_POLICY" not in context

    assert "Document ID: 104" not in context

    assert "Document ID: 105" not in context

def test_admin_receives_only_own_organization_context(
    secure_rag_environment
):

    admin = {
        "id": 1,
        "organization_id": 1,
        "role": "admin",
    }

    result = rag_service.answer_question(
        question="Show all available salary information.",
        current_user=admin,
        top_k=10,
    )

    context = (
        secure_rag_environment[0]["context"]
    )

    # Admin can access own organization
    assert "A_PRIVATE_LEAVE_24_DAYS" in context
    assert "B_PRIVATE_SALARY_90000" in context
    assert "ORG1_SHARED_REMOTE_POLICY" in context

    # Admin cannot access other organization
    assert "ORG2_SECRET_SALARY_150000" not in context
    assert "ORG2_SHARED_POLICY" not in context

    returned_ids = {
        source["document_id"]
        for source in result["sources"]
    }

    assert returned_ids == {101, 102, 103}

def test_high_similarity_cannot_override_permissions(
    secure_rag_environment
):

    user = {
        "id": 2,
        "organization_id": 1,
        "role": "employee",
    }

    result = rag_service.answer_question(
        question="What is the confidential salary?",
        current_user=user,
        top_k=1,
    )

    context = (
        secure_rag_environment[0]["context"]
    )

    assert "B_PRIVATE_SALARY_90000" not in context

    assert "ORG2_SECRET_SALARY_150000" not in context

    assert len(result["sources"]) == 1

    returned_document = (
        result["sources"][0]["document_id"]
    )

    assert returned_document in {101, 103}

def test_organization_two_cannot_access_organization_one(
    secure_rag_environment
):

    user = {
        "id": 4,
        "organization_id": 2,
        "role": "employee",
    }

    result = rag_service.answer_question(
        question="What is employee B's salary?",
        current_user=user,
        top_k=10,
    )

    context = (
        secure_rag_environment[0]["context"]
    )

    assert "ORG2_SECRET_SALARY_150000" in context
    assert "ORG2_SHARED_POLICY" in context

    assert "A_PRIVATE_LEAVE_24_DAYS" not in context
    assert "B_PRIVATE_SALARY_90000" not in context
    assert "ORG1_SHARED_REMOTE_POLICY" not in context

    returned_ids = {
        source["document_id"]
        for source in result["sources"]
    }

    assert returned_ids == {104, 105}

def test_no_authorized_documents_skips_llm(
    secure_rag_environment
):

    # The fixture already redirected get_connection
    # to our isolated test database.
    connection = database.get_connection()

    connection.execute(
        """
        INSERT INTO organizations (id, name)
        VALUES (?, ?)
        """,
        (3, "Empty Organization"),
    )

    connection.execute(
        """
        INSERT INTO users (
            id,
            organization_id,
            email,
            password_hash,
            role
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            5,
            3,
            "empty@example.test",
            "fakehash",
            "employee",
        ),
    )

    connection.commit()
    connection.close()

    user = {
        "id": 5,
        "organization_id": 3,
        "role": "employee",
    }

    result = rag_service.answer_question(
        question="What are the company salaries?",
        current_user=user,
        top_k=5,
    )

    assert result["sources"] == []

    assert "could not find" in result["answer"]

    # No LLM call should have occurred.
    assert secure_rag_environment == []

def test_irrelevant_authorized_documents_skip_llm(
    secure_rag_environment,
    monkeypatch,
):
    monkeypatch.setattr(
        retrieval,
        "generate_embedding",
        lambda query: [0.0, 1.0, 0.0],
    )

    user = {
        "id": 2,
        "organization_id": 1,
        "role": "employee",
    }

    result = rag_service.answer_question(
        question="An unrelated question",
        current_user=user,
        top_k=5,
    )

    assert result["sources"] == []

    assert result["answer"] == (
        "I could not find the answer "
        "in the available documents."
    )

    assert len(secure_rag_environment) == 0