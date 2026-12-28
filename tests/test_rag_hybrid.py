from types import SimpleNamespace
from unittest.mock import MagicMock

import psycopg
import pytest
from _pytest.monkeypatch import MonkeyPatch

from app.db import EMBEDDING_DIM, get_connection, init_db
from app.rag import HybridRAGEngine

TEST_DOC_IDS = (
    "test-policy-meals",
    "test-policy-laptop",
    "test-policy-overwrite",
    "policy-meals-2026",
)


def _delete_test_chunks() -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM document_chunks
                WHERE doc_id = ANY(%s) OR doc_id LIKE 'test-policy-%%';
                """,
                (list(TEST_DOC_IDS),),
            )


@pytest.fixture(scope="module")
def rag_engine() -> HybridRAGEngine:
    """Create a HybridRAGEngine against Postgres with deterministic mocked Gemini calls."""
    mp = MonkeyPatch()
    mp.setenv("GEMINI_API_KEY", "test-key")

    try:
        try:
            init_db(EMBEDDING_DIM)
        except psycopg.OperationalError as exc:
            pytest.skip(f"PostgreSQL/pgvector not reachable for integration test: {exc}")

        engine = HybridRAGEngine()

        def fake_embed(texts: list[str], task_type: str) -> list[list[float]]:
            vectors: list[list[float]] = []
            for text in texts:
                lower = text.lower()
                vec = [0.0] * EMBEDDING_DIM
                if any(k in lower for k in ("meal", "travel", "limit", "groceries", "receipt")):
                    vec[0] = 0.9
                    vec[1] = 0.1
                else:
                    vec[0] = 0.1
                    vec[1] = 0.9
                vectors.append(vec)
            return vectors

        mp.setattr(engine, "_embed_texts", fake_embed)

        mock_interactions = MagicMock()
        mock_interactions.create.return_value = SimpleNamespace(
            output_text=(
                "Meals are reimbursable up to $75/day [policy-meals-2026#chunk0], "
                "and groceries are excluded unless approved."
            )
        )
        engine.llm.client = SimpleNamespace(interactions=mock_interactions)

        yield engine
    finally:
        mp.undo()


@pytest.fixture(autouse=True)
def clean_test_chunks(rag_engine: HybridRAGEngine) -> None:
    """Isolate each test so leftover rows cannot skew vector/FTS rankings."""
    _delete_test_chunks()
    try:
        yield
    finally:
        _delete_test_chunks()


def test_hybrid_search_rrf_ranking_and_scores(rag_engine: HybridRAGEngine) -> None:
    rag_engine.ingest_document(
        doc_id="test-policy-meals",
        source_title="Expense Policy 2026",
        text=(
            "Meals during client travel are reimbursable up to $75 per day with itemized receipts. "
            "Groceries are not reimbursable unless explicitly approved."
        ),
    )
    rag_engine.ingest_document(
        doc_id="test-policy-laptop",
        source_title="Hardware Policy",
        text="Laptops and monitors require engineering manager approval before purchase.",
    )

    hits = rag_engine.hybrid_search(
        "client travel meals groceries reimbursable",
        top_k=2,
        rrf_k=60,
    )

    assert len(hits) == 2
    top = hits[0]
    assert top.doc_id == "test-policy-meals"
    assert top.chunk_index == 0
    assert top.vector_rank == 1
    assert top.fts_rank is not None and top.fts_rank >= 1

    expected_vec_score = 1.0 / (60 + top.vector_rank)
    expected_fts_score = 1.0 / (60 + top.fts_rank)
    assert top.vector_score == pytest.approx(expected_vec_score)
    assert top.fts_score == pytest.approx(expected_fts_score)
    assert top.rrf_score == pytest.approx(expected_vec_score + expected_fts_score)
    assert hits[0].rrf_score > hits[1].rrf_score


def test_ask_returns_grounded_answer_and_citations(rag_engine: HybridRAGEngine) -> None:
    rag_engine.ingest_document(
        doc_id="policy-meals-2026",
        source_title="Expense Policy 2026",
        text="Meals during client travel are reimbursable up to $75 per day with itemized receipts.",
    )

    result = rag_engine.ask(
        "What is the daily meal limit and are groceries reimbursable?",
        top_k=3,
    )

    assert "$75" in result["answer"]
    assert len(result["citations"]) >= 1

    first_citation = result["citations"][0]
    assert first_citation["doc_id"] == "policy-meals-2026"
    assert first_citation["chunk_index"] == 0
    assert "vector_score" in first_citation
    assert "fts_score" in first_citation
    assert "rrf_score" in first_citation
    assert first_citation["rrf_score"] > 0


def test_ingest_idempotent_overwrite(rag_engine: HybridRAGEngine) -> None:
    doc_id = "test-policy-overwrite"
    first_count = rag_engine.ingest_document(doc_id, "Draft", "Old policy text.")
    second_count = rag_engine.ingest_document(doc_id, "Final", "Updated $100 cap.")

    assert first_count == 1
    assert second_count == 1

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT content, source_title FROM document_chunks WHERE doc_id = %s;",
                (doc_id,),
            )
            rows = cur.fetchall()

    assert len(rows) == 1
    assert rows[0]["source_title"] == "Final"
    assert "$100" in rows[0]["content"]