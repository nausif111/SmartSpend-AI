from datetime import date
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class Category(str, Enum):
    FOOD = "Food & Dining"
    GROCERIES = "Groceries"
    TRANSPORT = "Transport & Fuel"
    UTILITIES = "Utilities"
    SHOPPING = "Shopping"
    ENTERTAINMENT = "Entertainment"
    TRAVEL = "Travel"
    OTHER = "Other"


class ParsedReceipt(BaseModel):
    merchant: str = Field(description="Store or vendor name.")
    amount: float = Field(description="Final total amount paid as a decimal number.")
    currency: str = Field(default="USD", description="3-letter ISO currency code.")
    transaction_date: Optional[date] = Field(
        default=None, description="Transaction date in YYYY-MM-DD format if present."
    )
    category: Category = Field(description="Best matching expense category.")
    confidence: float = Field(
        description="Model self-assessed confidence from 0.0 to 1.0."
    )


class ParseResponse(BaseModel):
    data: ParsedReceipt
    model: str
    latency_ms: float
    prompt_tokens: int
    output_tokens: int
    estimated_cost_usd: float