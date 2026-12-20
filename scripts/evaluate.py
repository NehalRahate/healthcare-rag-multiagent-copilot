"""Run the golden-set evaluation from the command line.

Usage:  python scripts/evaluate.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents import Orchestrator  # noqa: E402
from app.evaluation import evaluate  # noqa: E402
from app.rag import HybridRetriever  # noqa: E402
from app.seed import load_sample_documents  # noqa: E402


def main() -> None:
    retriever = HybridRetriever()
    load_sample_documents(retriever)
    metrics = evaluate(Orchestrator(retriever), top_k=4)
    summary = {k: v for k, v in metrics.items() if k != "rows"}
    print(json.dumps(summary, indent=2))
    for row in metrics["rows"]:
        ok = (row["recall_hit"] and row["grounded"]) if row["answerable"] else row["abstained"]
        print(f"{'PASS' if ok else 'FAIL'}  {row['question']}")


if __name__ == "__main__":
    main()
