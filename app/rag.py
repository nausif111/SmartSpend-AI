from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import os
import re
from typing import Any

from google import genai
from google.genai import types

from app.db import EMBEDDING_DIM, get_connection, init_db
from app.llm import LLMClient, MODEL_NAME

EMBEDDING_MODEL = "gemini-embedding-001"
_CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_.-]+)#chunk(\d+)\]")


@dataclass
class RetrievedChunk:
    id: int
    doc_id: str
    source_title: str
    chunk_index: int
    category: str | None
    document_date: date | None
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


def _build_metadata_filter_sql(
    category: str | None = None,
    doc_id: str | None = None,
    date_from: date | str | None = None,
    date_to: date | str | None = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if category:
        clauses.append("category = %s")
        params.append(category)
    if doc_id:
        clauses.append("doc_id = %s")
        params.append(doc_id)
    if date_from:
        clauses.append("document_date >= %s::date")
        params.append(str(date_from))
    if date_to:
        clauses.append("document_date <= %s::date")
        params.append(str(date_to))
    if not clauses:
        return "", []
    return " AND " + " AND ".join(clauses), params


def verify_citations(answer: str, hits: list[RetrievedChunk]) -> dict[str, Any]:
    """Verify inline [doc_id#chunkN] citations against retrieved chunk IDs."""
    allowed = {(h.doc_id, h.chunk_index) for h in hits}
    cited = [
        (match.group(1), int(match.group(2)))
        for match in _CITATION_PATTERN.finditer(answer or "")
    ]
    unique_cited = list(dict.fromkeys(cited))

    verified = [
        {"doc_id": doc, "chunk_index": idx}
        for doc, idx in unique_cited
        if (doc, idx) in allowed
    ]
    unverified = [
        {"doc_id": doc, "chunk_index": idx}
        for doc, idx in unique_cited
        if (doc, idx) not in allowed
    ]

    coverage = (len(verified) / len(unique_cited)) if unique_cited else 0.0
    warnings: list[str] = []
    if hits and not unique_cited:
        warnings.append("missing_inline_citations")
    if unverified:
        warnings.append("unverified_citations_detected")

    return {
        "grounded": len(verified) > 0 and len(unverified) == 0,
        "citation_coverage": round(coverage, 4),
        "verified_citations": verified,
        "unverified_citations": unverified,
        "warnings": warnings,
    }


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

    def ingest_document(
        self,
        doc_id: str,
        source_title: str,
        text: str,
        category: str | None = None,
        document_date: date | str | None = None,
    ) -> int:
        chunks = chunk_text(text)
        if not chunks:
            return 0

        vectors = self._embed_texts(chunks, task_type="RETRIEVAL_DOCUMENT")
        parsed_date = str(document_date) if document_date else None

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM document_chunks WHERE doc_id = %s;", (doc_id,))
                for idx, (content, vec) in enumerate(zip(chunks, vectors)):
                    cur.execute(
                        """
                        INSERT INTO document_chunks
                            (doc_id, source_title, chunk_index, category, document_date, content, embedding)
                        VALUES (%s, %s, %s, %s, %s::date, %s, %s::vector);
                        """,
                        (doc_id, source_title, idx, category, parsed_date, content, vec),
                    )
        return len(chunks)

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        rrf_k: int = 60,
        category: str | None = None,
        doc_id: str | None = None,
        date_from: date | str | None = None,
        date_to: date | str | None = None,
    ) -> list[RetrievedChunk]:
        query_vec = self._embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
        candidate_limit = max(top_k * 3, 15)
        filter_sql, filter_params = _build_metadata_filter_sql(
            category=category,
            doc_id=doc_id,
            date_from=date_from,
            date_to=date_to,
        )

        sql = f"""
            WITH vec_matches AS (
                SELECT
                    id,
                    ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS vec_rank
                FROM document_chunks
                WHERE TRUE{filter_sql}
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
                WHERE search_vector @@ websearch_to_tsquery('english', %s){filter_sql}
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
                d.category,
                d.document_date,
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
        """

        params: list[Any] = [
            query_vec,
            *filter_params,
            query_vec,
            candidate_limit,
            query,
            query,
            *filter_params,
            candidate_limit,
            rrf_k,
            rrf_k,
            rrf_k,
            rrf_k,
            top_k,
        ]

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows: list[dict[str, Any]] = cur.fetchall()

        return [
            RetrievedChunk(
                id=row["id"],
                doc_id=row["doc_id"],
                source_title=row["source_title"],
                chunk_index=row["chunk_index"],
                category=row.get("category"),
                document_date=row.get("document_date"),
                content=row["content"],
                vector_rank=row["vec_rank"],
                fts_rank=row["fts_rank"],
                vector_score=float(row["vector_score"]),
                fts_score=float(row["fts_score"]),
                rrf_score=float(row["rrf_score"]),
            )
            for row in rows
        ]

    def ask(
        self,
        question: str,
        top_k: int = 4,
        category: str | None = None,
        doc_id: str | None = None,
        date_from: date | str | None = None,
        date_to: date | str | None = None,
    ) -> dict[str, Any]:
        hits = self.hybrid_search(
            question,
            top_k=top_k,
            category=category,
            doc_id=doc_id,
            date_from=date_from,
            date_to=date_to,
        )
        if not hits:
            return {
                "answer": "No relevant documents were found in the knowledge base.",
                "citations": [],
                "verification": {
                    "grounded": False,
                    "citation_coverage": 0.0,
                    "verified_citations": [],
                    "unverified_citations": [],
                    "warnings": ["no_chunks_retrieved"],
                },
            }

        context_blocks = "\n\n".join(
            f"[{h.doc_id}#chunk{h.chunk_index} | {h.source_title} | category={h.category or 'none'} | date={h.document_date or 'none'}]\n{h.content}"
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
        answer_text = interaction.output_text or ""
        verification = verify_citations(answer_text, hits)

        return {
            "answer": answer_text,
            "citations": [
                {
                    "doc_id": h.doc_id,
                    "source_title": h.source_title,
                    "chunk_index": h.chunk_index,
                    "category": h.category,
                    "document_date": h.document_date.isoformat() if h.document_date else None,
                    "vector_rank": h.vector_rank,
                    "fts_rank": h.fts_rank,
                    "vector_score": round(h.vector_score, 6),
                    "fts_score": round(h.fts_score, 6),
                    "rrf_score": round(h.rrf_score, 6),
                }
                for h in hits
            ],
            "verification": verification,
        }