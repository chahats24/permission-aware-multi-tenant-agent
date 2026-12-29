import sqlite3
import json

import json

from embeddings import (
    EMBEDDING_DIMENSION,
    MODEL_NAME,
    get_embedding_model,
)
DATABASE_NAME = "agent.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_NAME)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection



def create_tables():
    connection = get_connection()

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS organizations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                organization_id INTEGER NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL
                    CHECK (role IN ('admin', 'employee')),
                FOREIGN KEY (organization_id)
                    REFERENCES organizations (id)
            )
        """)
        
        connection.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                organization_id INTEGER NOT NULL,
                created_by INTEGER NOT NULL,
                title TEXT NOT NULL
                    CHECK (length(trim(title)) > 0),
                content TEXT NOT NULL,
                visibility TEXT NOT NULL DEFAULT 'private'
                    CHECK (visibility IN ('private', 'organization')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (organization_id)
                    REFERENCES organizations (id),
                FOREIGN KEY (created_by)
                    REFERENCES users (id)
                
            )
        """)


        
        connection.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                organization_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
                content TEXT NOT NULL CHECK (length(trim(content)) > 0),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id)
                    REFERENCES documents (id) ON DELETE CASCADE,
                FOREIGN KEY (organization_id)
                    REFERENCES organizations (id),
                UNIQUE (document_id, chunk_index)
            )
        """)
        
        connection.execute("""
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id INTEGER NOT NULL UNIQUE,
                organization_id INTEGER NOT NULL,
                embedding TEXT NOT NULL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (chunk_id)
                    REFERENCES document_chunks (id) ON DELETE CASCADE,
                FOREIGN KEY (organization_id)
                    REFERENCES organizations (id)
            )
        """)




        connection.commit()

    finally:
        connection.close()


def save_document_chunks(document_id: int) -> int:
    from chunking import split_text_into_chunks

    connection = get_connection()

    try:
        document = connection.execute(
            """
            SELECT id, organization_id, content
            FROM documents
            WHERE id = ?
            """,
            (document_id,),
        ).fetchone()

        if document is None:
            raise ValueError("Document not found.")

        chunks = split_text_into_chunks(
            document["content"],
            chunk_size=300,
            overlap=50,
        )

        connection.execute(
            "DELETE FROM document_chunks WHERE document_id = ?",
            (document_id,),
        )

        connection.executemany(
            """
            INSERT INTO document_chunks
                (document_id, organization_id, chunk_index, content)
            VALUES (?, ?, ?, ?)
            """,
            [
                (
                    document["id"],
                    document["organization_id"],
                    index,
                    chunk,
                )
                for index, chunk in enumerate(chunks)
            ],
        )

        connection.commit()
        return len(chunks)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def save_document_embeddings(document_id: int) -> int:
    
    connection = get_connection()

    try:
        chunks = connection.execute(
            """
            SELECT
                dc.id,
                dc.organization_id,
                dc.content,
                d.organization_id AS document_organization_id
            FROM document_chunks AS dc
            JOIN documents AS d ON d.id = dc.document_id
            WHERE dc.document_id = ?
            ORDER BY dc.chunk_index
            """,
            (document_id,),
        ).fetchall()

        if not chunks:
            document_exists = connection.execute(
                "SELECT id FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()

            if document_exists is None:
                raise ValueError("Document not found.")

            return 0

        for chunk in chunks:
            if chunk["organization_id"] != chunk["document_organization_id"]:
                raise ValueError("Chunk organization does not match its document.")

        model = get_embedding_model()
        vectors = model.encode(
            [chunk["content"] for chunk in chunks],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        if vectors.shape != (len(chunks), EMBEDDING_DIMENSION):
            raise RuntimeError("Unexpected embedding dimensions.")

        for chunk, vector in zip(chunks, vectors):
            connection.execute(
                """
                INSERT INTO chunk_embeddings
                    (chunk_id, organization_id, embedding, model_name)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    organization_id = excluded.organization_id,
                    embedding = excluded.embedding,
                    model_name = excluded.model_name
                """,
                (
                    chunk["id"],
                    chunk["organization_id"],
                    json.dumps(vector.tolist()),
                    MODEL_NAME,
                ),
            )

        connection.commit()
        return len(chunks)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

def get_authorized_chunk_embeddings(current_user: dict) -> list[dict]:
    connection = get_connection()

    try:
        rows = connection.execute(
            """
            SELECT
                dc.id AS chunk_id,
                dc.document_id,
                dc.organization_id,
                dc.chunk_index,
                dc.content,
                ce.embedding,
                ce.model_name
            FROM document_chunks AS dc
            JOIN documents AS d
                ON d.id = dc.document_id
            JOIN chunk_embeddings AS ce
                ON ce.chunk_id = dc.id
            WHERE d.organization_id = ?
              AND dc.organization_id = d.organization_id
              AND ce.organization_id = d.organization_id
              AND (
                    ? = 'admin'
                    OR d.created_by = ?
                    OR d.visibility = 'organization'
              )
            ORDER BY dc.document_id, dc.chunk_index
            """,
            (
                current_user["organization_id"],
                current_user["role"],
                current_user["id"],
            ),
        ).fetchall()

        return [
            {
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "organization_id": row["organization_id"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "embedding": json.loads(row["embedding"]),
                "model_name": row["model_name"],
            }
            for row in rows
        ]

    finally:
        connection.close()
