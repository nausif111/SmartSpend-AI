import os
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

from app.db import EMBEDDING_DIM, get_connection, init_db
from app.llm import LLMClient, MODEL_NAME

EMBEDDING_MODEL = "gemini-embedding-001"


@dataclass
class RetrievedChunk:
    id: int
    doc_id: str
    source_title: str
    chunk_index: int
    content: str
    vector_rank: int | None
    fts_rank: int | None
    vector_score: float
    fts_score: float
    rrf_score: float


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks while preferring sentence/word boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            split_at = cleaned.rfind(". ", start, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start, end)
            if split_at > start + (chunk_size // 2):
                end = split_at + (1 if cleaned[split_at] == "." else 0)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start += step
    return chunks


class HybridRAGEngine:
    def __init__(self, embedding_model: str = EMBEDDING_MODEL) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in environment.")
        self.genai_client = genai.Client(api_key=api_key)
        self.embedding_model = embedding_model
        self.llm = LLMClient(model=MODEL_NAME)
        init_db(EMBEDDING_DIM)

    def _embed_texts(self, texts: list[str], task_type: str) -> list[list[float]]:
        response = self.genai_client.models.embed_content(
            model=self.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIM,
            ),
        )
        return [list(emb.values) for emb in response.embeddings]

    def ingest_document(self, doc_id: str, source_title: str, text: str) -> int:
        chunks = chunk_text(text)
        if not chunks:
            return 0

        vectors = self._embed_texts(chunks, task_type="RETRIEVAL_DOCUMENT")

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM document_chunks WHERE doc_id = %s;", (doc_id,))
                for idx, (content, vec) in enumerate(zip(chunks, vectors)):
                    cur.execute(
                        """
                        INSERT INTO document_chunks
                            (doc_id, source_title, chunk_index, content, embedding)
                        VALUES (%s, %s, %s, %s, %s::vector);
                        """,
                        (doc_id, source_title, idx, content, vec),
                    )
        return len(chunks)

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        query_vec = self._embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
        candidate_limit = max(top_k * 3, 15)

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    WITH vec_matches AS (
                        SELECT
                            id,
                            ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS vec_rank
                        FROM document_chunks
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                    ),
                    fts_matches AS (
                        SELECT
                            id,
                            ROW_NUMBER() OVER (
                                ORDER BY ts_rank_cd(
                                    search_vector,
                                    websearch_to_tsquery('english', %s)
                                ) DESC
                            ) AS fts_rank
                        FROM document_chunks
                        WHERE search_vector @@ websearch_to_tsquery('english', %s)
                        LIMIT %s
                    ),
                    combined AS (
                        SELECT
                            COALESCE(v.id, f.id) AS id,
                            v.vec_rank,
                            f.fts_rank,
                            COALESCE(1.0 / (%s + v.vec_rank), 0.0) AS vector_score,
                            COALESCE(1.0 / (%s + f.fts_rank), 0.0) AS fts_score,
                            COALESCE(1.0 / (%s + v.vec_rank), 0.0)
                            + COALESCE(1.0 / (%s + f.fts_rank), 0.0) AS rrf_score
                        FROM vec_matches v
                        FULL OUTER JOIN fts_matches f ON v.id = f.id
                    )
                    SELECT
                        c.id,
                        d.doc_id,
                        d.source_title,
                        d.chunk_index,
                        d.content,
                        c.vec_rank,
                        c.fts_rank,
                        c.vector_score,
                        c.fts_score,
                        c.rrf_score
                    FROM combined c
                    JOIN document_chunks d ON d.id = c.id
                    ORDER BY c.rrf_score DESC
                    LIMIT %s;
                    """,
                    (
                        query_vec,
                        query_vec,
                        candidate_limit,
                        query,
                        query,
                        candidate_limit,
                        rrf_k,
                        rrf_k,
                        rrf_k,
                        rrf_k,
                        top_k,
                    ),
                )
                rows: list[dict[str, Any]] = cur.fetchall()

        return [
            RetrievedChunk(
                id=row["id"],
                doc_id=row["doc_id"],
                source_title=row["source_title"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                vector_rank=row["vec_rank"],
                fts_rank=row["fts_rank"],
                vector_score=float(row["vector_score"]),
                fts_score=float(row["fts_score"]),
                rrf_score=float(row["rrf_score"]),
            )
            for row in rows
        ]

    def ask(self, question: str, top_k: int = 4) -> dict[str, Any]:
        hits = self.hybrid_search(question, top_k=top_k)
        if not hits:
            return {
                "answer": "No relevant documents were found in the knowledge base.",
                "citations": [],
            }

        context_blocks = "\n\n".join(
            f"[{h.doc_id}#chunk{h.chunk_index} | {h.source_title}]\n{h.content}"
            for h in hits
        )
        prompt = (
            "Answer the user's question using ONLY the retrieved context below. "
            "Cite sources inline like [doc_id#chunk0]. If the context is insufficient, say so.\n\n"
            f"Context:\n{context_blocks}\n\n"
            f"Question: {question}"
        )

        interaction = self.llm.client.interactions.create(
            model=self.llm.model,
            input=prompt,
            generation_config={"temperature": 0.1, "thinking_level": "low"},
        )

        return {
            "answer": interaction.output_text,
            "citations": [
                {
                    "doc_id": h.doc_id,
                    "source_title": h.source_title,
                    "chunk_index": h.chunk_index,
                    "vector_rank": h.vector_rank,
                    "fts_rank": h.fts_rank,
                    "vector_score": round(h.vector_score, 6),
                    "fts_score": round(h.fts_score, 6),
                    "rrf_score": round(h.rrf_score, 6),
                }
                for h in hits
            ],
        }