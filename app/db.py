import os
from contextlib import contextmanager
from typing import Iterator

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

EMBEDDING_DIM = 768
DEFAULT_DB_URL = (
    "postgresql://smartspend:smartspend_dev_password@localhost:5432/smartspend_llm"
)


def get_database_url() -> str:
    return os.getenv("DATABASE_URL", DEFAULT_DB_URL)


def _register_vector_safe(conn: psycopg.Connection) -> None:
    """Register pgvector only if the extension already exists in this database."""
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector';")
        if cur.fetchone() is not None:
            register_vector(conn)


@contextmanager
def get_connection() -> Iterator[psycopg.Connection]:
    conn = psycopg.connect(get_database_url(), row_factory=dict_row)
    try:
        _register_vector_safe(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(embedding_dim: int = EMBEDDING_DIM) -> None:
    """Enable pgvector and create chunks table + HNSW/GIN/metadata indexes for hybrid RAG."""
    conn = psycopg.connect(get_database_url(), row_factory=dict_row)
    try:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()

        register_vector(conn)

        with conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id BIGSERIAL PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    source_title TEXT NOT NULL,
                    chunk_index INT NOT NULL,
                    category TEXT,
                    document_date DATE,
                    content TEXT NOT NULL,
                    embedding vector({embedding_dim}) NOT NULL,
                    search_vector tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', coalesce(source_title, '') || ' ' || content)
                    ) STORED,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                ALTER TABLE document_chunks
                ADD COLUMN IF NOT EXISTS category TEXT,
                ADD COLUMN IF NOT EXISTS document_date DATE;
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
                ON document_chunks (doc_id);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_category
                ON document_chunks (category);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_document_date
                ON document_chunks (document_date);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_fts
                ON document_chunks USING GIN (search_vector);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                ON document_chunks USING hnsw (embedding vector_cosine_ops);
                """
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()