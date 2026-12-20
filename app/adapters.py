"""Optional adapters: Qdrant vector store, LLM generation, OCR/vision.

Honesty note: the default path uses none of these. Each adapter is a clean
interface with a guarded import / config check, so the app and tests run
with no packages, keys, or model downloads. Enabling one is a config change
plus the matching dependency — see README "Optional upgrades".
"""
from __future__ import annotations

import json
import urllib.request
from typing import Protocol

from app.config import settings


# --------------------------------------------------------------------------
# Vector store
# --------------------------------------------------------------------------
class VectorStore(Protocol):
    def upsert(self, source: str, text: str, vector: list[float]) -> None: ...
    def search(self, vector: list[float], top_k: int) -> list[dict]: ...


class QdrantVectorStore:
    """Qdrant-backed store. Requires `pip install qdrant-client` and a
    running Qdrant (docker-compose.yml provides one) plus an embedding
    model of your choice to produce vectors."""

    def __init__(self, url: str | None = None, collection: str | None = None) -> None:
        try:
            from qdrant_client import QdrantClient  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "qdrant-client is not installed; run `pip install qdrant-client` "
                "or keep USE_QDRANT=false to use the built-in hybrid retriever."
            ) from exc
        self._client = QdrantClient(url=url or settings.qdrant_url)
        self._collection = collection or settings.qdrant_collection

    def upsert(self, source: str, text: str, vector: list[float]) -> None:  # pragma: no cover
        from qdrant_client.models import PointStruct  # type: ignore
        import uuid

        self._client.upsert(
            collection_name=self._collection,
            points=[PointStruct(id=str(uuid.uuid4()), vector=vector,
                                payload={"source": source, "text": text})],
        )

    def search(self, vector: list[float], top_k: int = 4) -> list[dict]:  # pragma: no cover
        results = self._client.query_points(
            collection_name=self._collection, query=vector, limit=top_k
        ).points
        return [{"source": r.payload.get("source"), "text": r.payload.get("text"),
                 "score": r.score} for r in results]


# --------------------------------------------------------------------------
# LLM generation (OpenAI-compatible chat completions)
# --------------------------------------------------------------------------
class LLMGenerator:
    """Grounded generation over retrieved chunks.

    Disabled unless ENABLE_LLM_GENERATION=true and LLM_API_KEY is set.
    The extractive answer remains the fallback on any error, and citations
    + abstention rules are unchanged.
    """

    def __init__(self) -> None:
        self.enabled = settings.enable_llm and bool(settings.llm_api_key)

    def generate(self, question: str, contexts: list[str]) -> str | None:
        if not self.enabled:
            return None
        prompt = (
            "Answer using ONLY the context below. If the context does not "
            "contain the answer, say so. Do not give medical advice.\n\n"
            + "\n\n---\n\n".join(contexts)
            + f"\n\nQuestion: {question}"
        )
        body = json.dumps({
            "model": settings.llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }).encode()
        request = urllib.request.Request(
            f"{settings.llm_base_url.rstrip('/')}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {settings.llm_api_key}"},
        )
        try:  # pragma: no cover - needs a live endpoint
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.loads(response.read())
            return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None  # fall back to the extractive answer


# --------------------------------------------------------------------------
# OCR / vision for image uploads
# --------------------------------------------------------------------------
class OCRAdapter(Protocol):
    def extract_text(self, image_bytes: bytes, filename: str) -> str | None: ...


class NullOCRAdapter:
    """Default: no OCR engine configured.

    Returns None honestly instead of fabricating text. Images are stored
    with metadata and become searchable once a caption / extracted text is
    supplied, or when a real OCR/vision adapter is plugged in.
    """

    name = "none-configured"

    def extract_text(self, image_bytes: bytes, filename: str) -> str | None:
        return None


class TesseractOCRAdapter:  # pragma: no cover - optional dependency
    """Requires `pip install pytesseract pillow` and the tesseract binary."""

    name = "tesseract"

    def extract_text(self, image_bytes: bytes, filename: str) -> str | None:
        try:
            import io

            import pytesseract  # type: ignore
            from PIL import Image  # type: ignore
        except ImportError:
            return None
        try:
            return pytesseract.image_to_string(Image.open(io.BytesIO(image_bytes))).strip() or None
        except Exception:
            return None
