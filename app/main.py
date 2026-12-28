from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.db import EMBEDDING_DIM, init_db
from app.llm import LLMClient, MODEL_NAME
from app.rag import HybridRAGEngine


class ParseRequest(BaseModel):
    receipt_text: str = Field(..., min_length=1)


class IngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    source_title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db(EMBEDDING_DIM)
    app.state.llm_client = LLMClient(model=MODEL_NAME)
    app.state.rag_engine = HybridRAGEngine()
    try:
        yield
    finally:
        # Clean up pooled clients/resources if your classes expose close/aclose hooks.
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

    if hasattr(parsed, "model_dump"):
        return parsed.model_dump()
    if isinstance(parsed, dict):
        return parsed
    return {
        "merchant": getattr(parsed, "merchant", None),
        "total": getattr(parsed, "total", None),
        "currency": getattr(parsed, "currency", None),
        "category": getattr(parsed, "category", None),
    }


@app.post("/ingest")
def ingest_document(payload: IngestRequest, request: Request) -> dict[str, Any]:
    engine = _get_rag_engine(request)
    try:
        chunks_stored = engine.ingest_document(
            doc_id=payload.doc_id,
            source_title=payload.source_title,
            text=payload.text,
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
        return engine.ask(question=payload.question, top_k=payload.top_k)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Query failed: {exc}") from exc