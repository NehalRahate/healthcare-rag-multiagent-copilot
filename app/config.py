"""Environment-driven configuration. Defaults need no keys and no downloads."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Retrieval / abstention
    min_score: float = float(os.getenv("MIN_SCORE", "0.10"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    # Optional Qdrant vector store (off by default)
    use_qdrant: bool = os.getenv("USE_QDRANT", "false").lower() == "true"
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "healthcare_docs")
    # Optional OpenAI-compatible LLM generation (off by default)
    enable_llm: bool = os.getenv("ENABLE_LLM_GENERATION", "false").lower() == "true"
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    # Uploads
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "10"))


settings = Settings()

DISCLAIMER = (
    "Synthetic demo data only. This tool provides general information from "
    "the indexed documents; it is not medical advice and does not diagnose "
    "or treat any condition. For urgent symptoms call your local emergency "
    "number."
)
