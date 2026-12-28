from io import BytesIO
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.main import app


class FakeLLMClient:
    def __init__(self) -> None:
        self.last_call: dict[str, Any] = {}

    def parse_receipt(self, receipt_text: str) -> dict[str, Any]:
        self.last_call = {"mode": "text", "receipt_text": receipt_text}
        return {
            "merchant": "Corner Market",
            "purchase_date": "2026-12-20",
            "currency": "$",
            "subtotal": "18.00",
            "tax_amount": "1.48",
            "total": "19.48",
            "category": "groceries",
            "line_items": [
                {
                    "description": "Milk",
                    "quantity": 1,
                    "unit_price": "4.50",
                    "total_price": "4.50",
                    "category": "dairy",
                }
            ],
        }

    def parse_receipt_file(
        self,
        file_bytes: bytes,
        mime_type: str,
        hint_text: str | None = None,
    ) -> dict[str, Any]:
        self.last_call = {
            "mode": "file",
            "size": len(file_bytes),
            "mime_type": mime_type,
            "hint_text": hint_text,
        }
        return {
            "merchant": "Metro Coffee",
            "purchase_date": "2026-12-27",
            "currency": "USD",
            "subtotal": "10.00",
            "tax_amount": "0.83",
            "total": "10.83",
            "category": "dining",
            "line_items": [
                {
                    "description": "Latte",
                    "quantity": 2,
                    "unit_price": "5.00",
                    "total_price": "10.00",
                    "category": "coffee",
                }
            ],
        }


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr("app.main.init_db", lambda _dim: None)
    monkeypatch.setattr("app.main.HybridRAGEngine", lambda: object())
    fake_llm = FakeLLMClient()
    monkeypatch.setattr("app.main.LLMClient", lambda model=None: fake_llm)

    with TestClient(app) as test_client:
        test_client.app.state.seen_receipts = {}
        test_client.app.state.llm_client = fake_llm
        yield test_client


def test_parse_text_normalizes_and_detects_duplicate(client: TestClient) -> None:
    first = client.post("/parse", json={"receipt_text": "Corner Market 19.48", "doc_id": "rec-1"})
    assert first.status_code == 200
    body1 = first.json()
    assert body1["currency"] == "USD"
    assert body1["duplicate_of"] is None
    assert body1["warnings"] == []

    second = client.post("/parse", json={"receipt_text": "Corner Market 19.48", "doc_id": "rec-2"})
    assert second.status_code == 200
    body2 = second.json()
    assert body2["receipt_fingerprint"] == body1["receipt_fingerprint"]
    assert body2["duplicate_of"] == "rec-1"


def test_parse_file_accepts_png_and_pdf(client: TestClient) -> None:
    png_bytes = b"\x89PNG\r\n\x1a\nfake-image"
    resp = client.post(
        "/parse/file",
        files={"file": ("receipt.png", BytesIO(png_bytes), "image/png")},
        data={"doc_id": "img-1", "receipt_text": "Morning coffee"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["merchant"] == "Metro Coffee"
    assert data["currency"] == "USD"
    assert data["line_items"][0]["description"] == "Latte"
    assert client.app.state.llm_client.last_call["mime_type"] == "image/png"


def test_parse_file_rejects_unsupported_mime(client: TestClient) -> None:
    resp = client.post(
        "/parse/file",
        files={"file": ("notes.txt", BytesIO(b"hello"), "text/plain")},
    )
    assert resp.status_code == 415


def test_parse_file_rejects_empty_file(client: TestClient) -> None:
    resp = client.post(
        "/parse/file",
        files={"file": ("empty.pdf", BytesIO(b""), "application/pdf")},
    )
    assert resp.status_code == 400