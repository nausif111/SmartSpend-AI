from app.llm import LLMClient

sample_receipt = """
H-E-B #492
Rosenberg, TX
12/26/2026 05:42 PM
Bananas 1.48
Chicken Breast 12.99
Olive Oil 9.50
TAX 0.78
TOTAL 24.75
"""

client = LLMClient()
result = client.parse_receipt(sample_receipt)
print(result.model_dump_json(indent=2))