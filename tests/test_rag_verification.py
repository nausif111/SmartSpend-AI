from datetime import date
from typing import Any

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.main import AskRequest, IngestRequest, app
from app.rag import (
    RetrievedChunk,
    _build_metadata_filter_sql,
    chunk_text,
    verify_citations,
)


def _make_hit(doc_id: str, chunk_index: int) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_index + 1,
        doc_id=doc_id,
        source_title=f"{doc_id} title",
        chunk_index=chunk_index,
        category="dining",
        document_date=date(2026, 12, 20),
        content="Sample receipt chunk",
        vector_rank=1,
        fts_rank=1,
        vector_score=0.9,
        fts_score=0.5,
        rrf_score=0.03,
    )


def test_verify_citations_grounded_and_deduplicated() -> None:
    hits = [_make_hit("rec-1", 0), _make_hit("rec-2", 1)]
    answer = "Total was $34.50 [rec-1#chunk0] and tax was $2.84 [rec-1#chunk0] [rec-2#chunk1]."

    result = verify_citations(answer, hits)

    assert result["grounded"] is True
    assert result["citation_coverage"] == 1.0
    assert result["verified_citations"] == [
        {"doc_id": "rec-1", "chunk_index": 0},
        {"doc_id": "rec-2", "chunk_index": 1},
    ]
    assert result["unverified_citations"] == []
    assert result["warnings"] == []


def test_verify_citations_detects_unverified_and_mixed() -> None:
    hits = [_make_hit("rec-1", 0)]
    answer = "Valid [rec-1#chunk0] and stale [rec-999#chunk3]."

    result = verify_citations(answer, hits)

    assert result["grounded"] is False
    assert result["citation_coverage"] == 0.5
    assert result["verified_citations"] == [{"doc_id": "rec-1", "chunk_index": 0}]
    assert result["unverified_citations"] == [{"doc_id": "rec-999", "chunk_index": 3}]
    assert "unverified_citations_detected" in result["warnings"]


def test_verify_citations_missing_inline_citations() -> None:
    hits = [_make_hit("rec-1", 0)]
    result = verify_citations("The total was $34.50.", hits)

    assert result["grounded"] is False
    assert result["citation_coverage"] == 0.0
    assert "missing_inline_citations" in result["warnings"]


def test_build_metadata_filter_sql_parameterized() -> None:
    assert _build_metadata_filter_sql() == ("", [])

    sql, params = _build_metadata_filter_sql(
        category="groceries",
        doc_id="rec-42",
        date_from=date(2026, 12, 1),
        date_to="2026-12-31",
    )
    assert "category = %s" in sql
    assert "doc_id = %s" in sql
    assert "document_date >= %s::date" in sql
    assert "document_date <= %s::date" in sql
    assert params == ["groceries", "rec-42", "2026-12-01", "2026-12-31"]


def test_chunk_text_boundaries() -> None:
    assert chunk_text("   ") == []
    assert chunk_text("Short receipt.") == ["Short receipt."]

    long_text = " ".join(f"Line item {i} costs $5.00." for i in range(60))
    chunks = chunk_text(long_text, chunk_size=120, overlap=20)
    assert len(chunks) > 1
    assert all(chunks)


def test_request_models_validate_metadata_filters() -> None:
    ingest = IngestRequest(
        doc_id="doc-1",
        source_title="Receipt",
        text="Pizza Hut 34.50",
        category="dining",
        document_date="2026-12-20",
    )
    assert ingest.document_date == date(2026, 12, 20)

    ask = AskRequest(
        question="How much did I spend?",
        top_k=5,
        category="dining",
        date_from="2026-12-01",
        date_to="2026-12-31",
    )
    assert ask.top_k == 5

    with pytest.raises(ValidationError):
        AskRequest(question="Bad date", date_from="not-a-date")


def test_routes_forward_metadata_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    class FakeRAGEngine:
        def ingest_document(self, **kwargs: Any) -> int:
            calls["ingest"] = kwargs
            return 2

        def ask(self, **kwargs: Any) -> dict[str, Any]:
            calls["ask"] = kwargs
            return {
                "answer": "Spent $34.50 [doc-1#chunk0].",
                "citations": [],
                "verification": {"grounded": True, "warnings": []},
            }

    monkeypatch.setattr("app.main.init_db", lambda _dim: None)
    monkeypatch.setattr("app.main.LLMClient", lambda model=None: object())
    monkeypatch.setattr("app.main.HybridRAGEngine", lambda: FakeRAGEngine())

    with TestClient(app) as client:
        client.app.state.rag_engine = FakeRAGEngine()

        ingest_resp = client.post(
            "/ingest",
            json={
                "doc_id": "doc-1",
                "source_title": "Receipt",
                "text": "Pizza Hut 34.50",
                "category": "dining",
                "document_date": "2026-12-20",
            },
        )
        assert ingest_resp.status_code == 200
        assert calls["ingest"] == {
            "doc_id": "doc-1",
            "source_title": "Receipt",
            "text": "Pizza Hut 34.50",
            "category": "dining",
            "document_date": date(2026, 12, 20),
        }

        ask_resp = client.post(
            "/ask",
            json={
                "question": "What did I spend?",
                "top_k": 3,
                "category": "dining",
                "doc_id": "doc-1",
                "date_from": "2026-12-01",
                "date_to": "2026-12-31",
            },
        )
        assert ask_resp.status_code == 200
        assert ask_resp.json()["verification"]["grounded"] is True
        assert calls["ask"] == {
            "question": "What did I spend?",
            "top_k": 3,
            "category": "dining",
            "doc_id": "doc-1",
            "date_from": date(2026, 12, 1),
            "date_to": date(2026, 12, 31),
        }