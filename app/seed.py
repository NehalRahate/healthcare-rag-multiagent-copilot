"""Load the synthetic sample documents into a retriever."""
from __future__ import annotations

from pathlib import Path

from app.pii import redact_pii
from app.rag import HybridRetriever

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_documents"


def load_sample_documents(retriever: HybridRetriever) -> list[dict]:
    loaded = []
    for path in sorted(SAMPLE_DIR.glob("*.txt")):
        text = redact_pii(path.read_text(encoding="utf-8")).text
        chunks = retriever.add_document(path.name, text, modality="text")
        loaded.append({"source": path.name, "modality": "text",
                       "chunks": chunks, "status": "indexed"})
    return loaded
