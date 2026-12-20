"""Golden-set evaluation: recall@k, grounded rate, abstention accuracy.

Retrieval quality and answer behaviour are measured separately — the
distinction interviewers probe. A system can retrieve the right chunk and
still answer badly, or abstain correctly only because retrieval failed.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.agents import Orchestrator

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_golden_set(path: Path | None = None) -> list[dict]:
    return json.loads((path or DATA_DIR / "golden_qa.json").read_text(encoding="utf-8"))


def evaluate(orchestrator: Orchestrator, golden: list[dict] | None = None,
             top_k: int = 4) -> dict:
    golden = golden if golden is not None else load_golden_set()
    rows = []
    for item in golden:
        state = orchestrator.run(item["question"], top_k=top_k)
        cited_docs = [c["document"] for c in state["citations"]]
        expected = item.get("expected_source")
        rows.append({
            "question": item["question"],
            "answerable": item["answerable"],
            "expected_source": expected,
            "cited_documents": cited_docs,
            "grounded": state["grounded"],
            "route": state["route"],
            "recall_hit": bool(expected and expected in cited_docs),
            "abstained": not state["grounded"],
        })

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    def rate(numerator: int, denominator: int) -> float:
        return round(numerator / denominator, 4) if denominator else 0.0

    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "recall_at_k": rate(sum(r["recall_hit"] for r in answerable), len(answerable)),
        "k": top_k,
        "grounded_rate": rate(sum(r["grounded"] for r in answerable), len(answerable)),
        "abstention_accuracy": rate(
            sum(r["abstained"] for r in unanswerable), len(unanswerable)),
        "rows": rows,
    }
