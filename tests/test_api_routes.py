from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import app.db as db_module
import app.llm as llm_module
import app.main as main_module
import app.rag as rag_module


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create a TestClient with mocked DB init, LLM client, and RAG engine."""
    monkeypatch.setattr(db_module, "init_db", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(main_module, "init_db", lambda *args, **kwargs: None, raising=False)

    fake_rag = MagicMock()
    fake_rag.ingest_document.return_value = 1
    fake_rag.ask.return_value = {
        "answer": "Meals are reimbursable up to $75/day [policy-meals-2026#chunk0].",
        "citations": [
            {
                "doc_id": "policy-meals-2026",
                "source_title": "Expense Policy 2026",
                "chunk_index": 0,
                "vector_rank": 1,
                "fts_rank": 1,
                "vector_score": 0.016393,
                "fts_score": 0.016393,
                "rrf_score": 0.032787,
            }
        ],
    }

    fake_llm = MagicMock()
    fake_llm.parse_receipt.return_value = SimpleNamespace(
        merchant="Pizza Hut",
        total=34.50,
        currency="USD",
        category="Meals",
    )

    monkeypatch.setattr(llm_module, "LLMClient", lambda *a, **kw: fake_llm, raising=False)
    monkeypatch.setattr(rag_module, "HybridRAGEngine", lambda *a, **kw: fake_rag, raising=False)
    monkeypatch.setattr(main_module, "LLMClient", lambda *a, **kw: fake_llm, raising=False)
    monkeypatch.setattr(main_module, "HybridRAGEngine", lambda *a, **kw: fake_rag, raising=False)

    with TestClient(main_module.app, raise_server_exceptions=False) as test_client:
        test_client.app.state.llm_client = fake_llm
        test_client.app.state.rag_engine = fake_rag
        test_client._fake_llm = fake_llm  # type: ignore[attr-defined]
        test_client._fake_rag = fake_rag  # type: ignore[attr-defined]
        yield test_client


def test_health_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_parse_success_and_validation_error(client: TestClient) -> None:
    ok_resp = client.post(
        "/parse",
        json={"receipt_text": "Pizza Hut #111 Total: $34.50 USD"},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["merchant"] == "Pizza Hut"
    assert body["total"] == 34.50

    bad_resp = client.post("/parse", json={})
    assert bad_resp.status_code == 422


def test_parse_upstream_failure_returns_error_status(client: TestClient) -> None:
    client._fake_llm.parse_receipt.side_effect = RuntimeError("Gemini quota exceeded")  # type: ignore[attr-defined]

    resp = client.post(
        "/parse",
        json={"receipt_text": "Pizza Hut #111 Total: $34.50 USD"},
    )
    assert resp.status_code in (500, 502, 503)


def test_ingest_success_and_validation_error(client: TestClient) -> None:
    ok_resp = client.post(
        "/ingest",
        json={
            "doc_id": "policy-meals-2026",
            "source_title": "Expense Policy 2026",
            "text": "Meals are reimbursable up to $75 per day.",
        },
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["doc_id"] == "policy-meals-2026"
    assert body["chunks_stored"] == 1

    bad_resp = client.post("/ingest", json={"doc_id": "missing-text"})
    assert bad_resp.status_code == 422


def test_ingest_db_failure_returns_error_status(client: TestClient) -> None:
    client._fake_rag.ingest_document.side_effect = RuntimeError("DB write failed")  # type: ignore[attr-defined]

    resp = client.post(
        "/ingest",
        json={
            "doc_id": "policy-meals-2026",
            "source_title": "Expense Policy 2026",
            "text": "Meals are reimbursable up to $75 per day.",
        },
    )
    assert resp.status_code in (500, 503)


def test_ask_success_validation_and_error_handling(client: TestClient) -> None:
    ok_resp = client.post(
        "/ask",
        json={"question": "What is the daily meal limit?", "top_k": 3},
    )
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert "$75" in data["answer"]
    assert isinstance(data["citations"], list)

    bad_resp = client.post("/ask", json={"question": "Valid question", "top_k": 0})
    assert bad_resp.status_code in (400, 422)

    client._fake_rag.ask.side_effect = RuntimeError("Vector index unavailable")  # type: ignore[attr-defined]
    err_resp = client.post(
        "/ask",
        json={"question": "What is the daily meal limit?", "top_k": 3},
    )
    assert err_resp.status_code in (500, 503)
