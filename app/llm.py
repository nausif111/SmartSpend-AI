import os
import time
from dotenv import load_dotenv
from google import genai
from app.schemas import ParsedReceipt, ParseResponse

load_dotenv()

# Current paid-tier reference rates (per 1M tokens) for cost estimation
MODEL_NAME = "gemini-3.5-flash-lite"
MODEL_PRICING = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-hydrogen": (1.50, 7.50),
}
DEFAULT_PRICING = (0.30, 2.50)


class LLMClient:
    def __init__(self, model: str = MODEL_NAME):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in environment.")
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def parse_receipt(self, raw_text: str) -> ParseResponse:
        system_instruction = (
            "You are a precise financial receipt parser. "
            "Extract the transaction details strictly from the provided receipt text. "
            "Do not guess missing dates; return null if absent."
        )

        start = time.perf_counter()
        interaction = self.client.interactions.create(
            model=self.model,
            system_instruction=system_instruction,
            input=raw_text,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": ParsedReceipt.model_json_schema(),
            },
            generation_config={
                "temperature": 0.0,
                "thinking_level": "low",
            },
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        # Validate strictly with Pydantic
        parsed = ParsedReceipt.model_validate_json(interaction.output_text)

        # Track usage (fallback to 0 if metadata shape varies)
        usage = getattr(interaction, "usage", None)
        prompt_tokens = getattr(usage, "total_input_tokens", 0) or 0
        output_tokens = getattr(usage, "total_output_tokens", 0) or 0
        thought_tokens = getattr(usage, "total_thought_tokens", 0) or 0
        billable_output = output_tokens + thought_tokens
        input_rate, output_rate = MODEL_PRICING.get(self.model, DEFAULT_PRICING)
        estimated_cost = (
            (prompt_tokens / 1_000_000) * input_rate
            + (billable_output / 1_000_000) * output_rate
        )

        return ParseResponse(
            data=parsed,
            model=self.model,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=round(estimated_cost, 6),
            total_thought_tokens = thought_tokens,
        )