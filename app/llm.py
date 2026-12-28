from __future__ import annotations

import json
import os
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


class LineItemPayload(BaseModel):
    description: str
    quantity: float = 1.0
    unit_price: float | None = None
    total_price: float | None = None
    category: str | None = None


class ReceiptExtractionPayload(BaseModel):
    merchant: str | None = None
    purchase_date: str | None = Field(default=None, description="ISO date YYYY-MM-DD if present")
    currency: str | None = Field(default=None, description="3-letter ISO currency code or symbol")
    subtotal: float | None = None
    tax_amount: float | None = None
    total: float | None = None
    category: str | None = None
    line_items: list[LineItemPayload] = Field(default_factory=list)


_TEXT_PARSE_PROMPT = """Extract structured receipt details from the following receipt text.
Return JSON matching the schema. Use null for unknown numeric/date/string fields.
Receipt text:
"""

_MULTIMODAL_PARSE_PROMPT = """Extract structured receipt details from the attached receipt image or PDF.
Return JSON matching the schema. Use null for unknown numeric/date/string fields.
"""


class LLMClient:
    def __init__(self, model: str = MODEL_NAME, api_key: str | None = None) -> None:
        self.model = model
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=resolved_key) if resolved_key else genai.Client()

    def _generate_receipt(self, contents: list[Any]) -> dict[str, Any]:
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ReceiptExtractionPayload,
                temperature=0.0,
            ),
        )
        raw_text = (response.text or "").strip()
        if not raw_text:
            raise ValueError("Empty response from Gemini while parsing receipt.")
        return json.loads(raw_text)

    def parse_receipt(self, receipt_text: str) -> dict[str, Any]:
        return self._generate_receipt([f"{_TEXT_PARSE_PROMPT}{receipt_text}"])

    def parse_receipt_file(
        self,
        file_bytes: bytes,
        mime_type: str,
        hint_text: str | None = None,
    ) -> dict[str, Any]:
        parts: list[Any] = [
            types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
            _MULTIMODAL_PARSE_PROMPT,
        ]
        if hint_text:
            parts.append(f"Additional context/hint: {hint_text}")
        return self._generate_receipt(parts)