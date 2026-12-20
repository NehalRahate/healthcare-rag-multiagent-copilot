from app.agents import Orchestrator
from app.evaluation import evaluate, load_golden_set
from app.rag import HybridRetriever
from app.seed import load_sample_documents


def test_golden_set_shape():
    golden = load_golden_set()
    assert len(golden) >= 15
    assert any(not item["answerable"] for item in golden)


def test_evaluation_metrics_are_strong():
    retriever = HybridRetriever()
    load_sample_documents(retriever)
    metrics = evaluate(Orchestrator(retriever), top_k=4)
    assert metrics["recall_at_k"] >= 0.85
    assert metrics["grounded_rate"] >= 0.85
    assert metrics["abstention_accuracy"] == 1.0
