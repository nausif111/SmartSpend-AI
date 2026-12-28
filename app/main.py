from contextlib import asynccontextmanager
from datetime import date
from decimal import Decimal
import hashlib
import json
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field, PlainSerializer

from app.db import EMBEDDING_DIM, init_db
from app.llm import LLMClient, MODEL_NAME
from app.rag import HybridRAGEngine

Money = Annotated[
    Decimal | None,
    PlainSerializer(lambda v: float(v) if v is not None else None, when_used="json"),
]

MAX_RECEIPT_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "application/pdf",
}

CURRENCY_SYMBOLS = {
    "$": "USD",
    "US$": "USD",
    "€": "EUR",
    "£": "GBP",
    "₹": "INR",
    "¥": "JPY",
    "CA$": "CAD",
    "A$": "AUD",
}


class ParseRequest(BaseModel):
    receipt_text: str = Field(..., min_length=1)
    doc_id: str | None = None


class LineItem(BaseModel):
    description: str = Field(..., min_length=1)
    quantity: Annotated[
        Decimal,
        PlainSerializer(lambda v: float(v), when_used="json"),
    ] = Field(default=Decimal("1"))
    unit_price: Money | None = None
    total_price: Money | None = None
    category: str | None = None


class ParsedReceipt(BaseModel):
    merchant: str | None = None
    purchase_date: date | None = None
    currency: str | None = None
    subtotal: Money | None = None
    tax_amount: Money | None = None
    total: Money | None = None
    category: str | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    receipt_fingerprint: str
    duplicate_of: str | None = None
    warnings: list[str] = Field(default_factory=list)


class IngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    source_title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    category: str | None = None
    document_date: date | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)
    category: str | None = None
    doc_id: str | None = None
    date_from: date | None = None
    date_to: date | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db(EMBEDDING_DIM)
    app.state.llm_client = LLMClient(model=MODEL_NAME)
    app.state.rag_engine = HybridRAGEngine()
    app.state.seen_receipts = {}  # fingerprint -> doc_id/label (swap for DB-backed store)
    try:
        yield
    finally:
        rag = getattr(app.state, "rag_engine", None)
        if rag is not None and hasattr(rag, "close"):
            rag.close()


app = FastAPI(title="SmartSpend-AI", lifespan=lifespan)


def _get_llm_client(request: Request) -> LLMClient:
    client = getattr(request.app.state, "llm_client", None)
    if client is None:
        client = LLMClient(model=MODEL_NAME)
        request.app.state.llm_client = client
    return client


def _get_rag_engine(request: Request) -> HybridRAGEngine:
    engine = getattr(request.app.state, "rag_engine", None)
    if engine is None:
        engine = HybridRAGEngine()
        request.app.state.rag_engine = engine
    return engine


def _normalize_currency(raw_currency: Any, raw_total: Any) -> str | None:
    if isinstance(raw_currency, str) and raw_currency.strip():
        cleaned = raw_currency.strip().upper()
        if cleaned in CURRENCY_SYMBOLS:
            return CURRENCY_SYMBOLS[cleaned]
        if len(cleaned) == 3 and cleaned.isalpha():
            return cleaned

    if isinstance(raw_total, str):
        for symbol, code in CURRENCY_SYMBOLS.items():
            if symbol in raw_total:
                return code
    return None


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, float)):
        return Decimal(str(value))
    if isinstance(value, str):
        cleaned = value.strip()
        for symbol in CURRENCY_SYMBOLS:
            cleaned = cleaned.replace(symbol, "")
        cleaned = cleaned.replace(",", "").strip()
        try:
            return Decimal(cleaned)
        except Exception:
            return None
    return None


def _compute_fingerprint(
    merchant: str | None,
    purchase_date: date | None,
    currency: str | None,
    total: Decimal | None,
    line_items: list[LineItem],
    fallback_bytes: bytes | None = None,
) -> str:
    payload = {
        "merchant": (merchant or "").strip().lower(),
        "purchase_date": purchase_date.isoformat() if purchase_date else None,
        "currency": (currency or "").strip().upper(),
        "total": str(total) if total is not None else None,
        "line_items": [
            {
                "description": item.description.strip().lower(),
                "quantity": str(item.quantity),
                "total_price": str(item.total_price) if item.total_price is not None else None,
            }
            for item in line_items
        ],
    }
    serialized = json.dumps(payload, sort_keys=True)
    if serialized == '{"currency": "", "line_items": [], "merchant": "", "purchase_date": null, "total": null}' and fallback_bytes:
        return hashlib.sha256(fallback_bytes).hexdigest()
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _normalize_receipt(
    raw: Any,
    request: Request,
    doc_id: str | None = None,
    fallback_bytes: bytes | None = None,
) -> dict[str, Any]:
    if hasattr(raw, "model_dump"):
        data = raw.model_dump()
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        data = {
            "merchant": getattr(raw, "merchant", None),
            "total": getattr(raw, "total", None),
            "currency": getattr(raw, "currency", None),
            "category": getattr(raw, "category", None),
        }

    warnings: list[str] = list(data.get("warnings") or [])
    currency = _normalize_currency(data.get("currency"), data.get("total"))
    if currency is None:
        warnings.append("missing_or_unrecognized_currency")

    subtotal = _to_decimal(data.get("subtotal"))
    tax_amount = _to_decimal(data.get("tax_amount") or data.get("tax"))
    total = _to_decimal(data.get("total") or data.get("total_amount"))

    if subtotal is not None and tax_amount is not None and total is not None:
        expected = subtotal + tax_amount
        if abs(expected - total) > Decimal("0.05"):
            warnings.append("subtotal_plus_tax_mismatch")

    raw_date = data.get("purchase_date") or data.get("date")
    purchase_date: date | None = None
    if isinstance(raw_date, date):
        purchase_date = raw_date
    elif isinstance(raw_date, str) and raw_date.strip():
        try:
            purchase_date = date.fromisoformat(raw_date.strip()[:10])
        except ValueError:
            warnings.append("invalid_purchase_date")

    line_items: list[LineItem] = []
    for item in data.get("line_items") or []:
        if isinstance(item, LineItem):
            line_items.append(item)
        elif isinstance(item, dict) and item.get("description"):
            line_items.append(
                LineItem(
                    description=str(item["description"]).strip(),
                    quantity=_to_decimal(item.get("quantity")) or Decimal("1"),
                    unit_price=_to_decimal(item.get("unit_price")),
                    total_price=_to_decimal(item.get("total_price")),
                    category=item.get("category"),
                )
            )

    merchant = data.get("merchant")
    fingerprint = _compute_fingerprint(
        merchant=merchant,
        purchase_date=purchase_date,
        currency=currency,
        total=total,
        line_items=line_items,
        fallback_bytes=fallback_bytes,
    )

    seen_receipts: dict[str, str] = getattr(request.app.state, "seen_receipts", {})
    duplicate_of = seen_receipts.get(fingerprint)
    if duplicate_of is None:
        seen_receipts[fingerprint] = doc_id or fingerprint
        request.app.state.seen_receipts = seen_receipts

    parsed = ParsedReceipt(
        merchant=merchant,
        purchase_date=purchase_date,
        currency=currency,
        subtotal=subtotal,
        tax_amount=tax_amount,
        total=total,
        category=data.get("category"),
        line_items=line_items,
        receipt_fingerprint=fingerprint,
        duplicate_of=duplicate_of,
        warnings=warnings,
    )
    return parsed.model_dump(mode="json")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/parse")
def parse_receipt(payload: ParseRequest, request: Request) -> dict[str, Any]:
    client = _get_llm_client(request)
    try:
        parsed = client.parse_receipt(payload.receipt_text)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Receipt parsing failed: {exc}") from exc

    return _normalize_receipt(parsed, request=request, doc_id=payload.doc_id)


@app.post("/parse/file")
async def parse_receipt_file(
    request: Request,
    file: UploadFile = File(...),
    doc_id: str | None = Form(default=None),
    receipt_text: str | None = Form(default=None),
) -> dict[str, Any]:
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{content_type}'. Allowed: {sorted(ALLOWED_MIME_TYPES)}",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded receipt file is empty.")
    if len(file_bytes) > MAX_RECEIPT_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {MAX_RECEIPT_BYTES} bytes.",
        )

    client = _get_llm_client(request)
    try:
        if hasattr(client, "parse_receipt_file"):
            parsed = client.parse_receipt_file(
                file_bytes=file_bytes,
                mime_type=content_type,
                hint_text=receipt_text,
            )
        else:
            # Fallback if your LLMClient only exposes parse_receipt(text)
            fallback_prompt = receipt_text or f"Uploaded receipt: {file.filename}"
            parsed = client.parse_receipt(fallback_prompt)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Receipt parsing failed: {exc}") from exc

    return _normalize_receipt(
        parsed,
        request=request,
        doc_id=doc_id or file.filename,
        fallback_bytes=file_bytes,
    )


@app.post("/ingest")
def ingest_document(payload: IngestRequest, request: Request) -> dict[str, Any]:
    engine = _get_rag_engine(request)
    try:
        chunks_stored = engine.ingest_document(
            doc_id=payload.doc_id,
            source_title=payload.source_title,
            text=payload.text,
            category=payload.category,
            document_date=payload.document_date,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Ingestion failed: {exc}") from exc

    return {
        "doc_id": payload.doc_id,
        "chunks_stored": chunks_stored,
    }


@app.post("/ask")
def ask_question(payload: AskRequest, request: Request) -> dict[str, Any]:
    engine = _get_rag_engine(request)
    try:
        return engine.ask(
                    question=payload.question,
                    top_k=payload.top_k,
                    category=payload.category,
                    doc_id=payload.doc_id,
                    date_from=payload.date_from,
                    date_to=payload.date_to,
                )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Query failed: {exc}") from exc