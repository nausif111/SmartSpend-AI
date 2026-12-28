import argparse
import json
from pathlib import Path
from typing import Any

from app.rag import HybridRAGEngine


def evaluate_rag(engine: HybridRAGEngine, cases: list[dict[str, Any]]) -> dict[str, float]:
    hit_count = 0
    total = len(cases)
    for case in cases:
        top_k = case.get("top_k", 4)
        hits = engine.hybrid_search(
            query=case["query"],
            top_k=top_k,
            category=case.get("category"),
            doc_id=case.get("doc_id"),
            date_from=case.get("date_from"),
            date_to=case.get("date_to"),
        )
        retrieved_docs = {h.doc_id for h in hits}
        expected_docs = set(case["expected_doc_ids"])
        if expected_docs & retrieved_docs:
            hit_count += 1
    return {"rag_recall_at_k": round(hit_count / total, 4) if total else 0.0}


def evaluate_receipts(cases: list[dict[str, Any]]) -> dict[str, float]:
    if not cases:
        return {"receipt_field_accuracy": 0.0}
    fields = ("merchant", "currency", "total")
    correct = 0
    checks = 0
    for case in cases:
        actual = case["actual"]
        expected = case["expected"]
        for field in fields:
            checks += 1
            if actual.get(field) == expected.get(field):
                correct += 1
    return {"receipt_field_accuracy": round(correct / checks, 4) if checks else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden-set evaluation for SmartSpend-AI")
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.dataset.read_text(encoding="utf-8"))
    report: dict[str, Any] = {}

    if data.get("rag_cases"):
        engine = HybridRAGEngine()
        report.update(evaluate_rag(engine, data["rag_cases"]))
    if data.get("receipt_cases"):
        report.update(evaluate_receipts(data["receipt_cases"]))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()