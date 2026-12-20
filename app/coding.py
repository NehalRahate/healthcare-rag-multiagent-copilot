"""ICD-10 / CPT coding prediction from a clinical document (RAG).

Workflow: PDF/text in -> PII redaction -> page-aware evidence units ->
hybrid retrieval (the same TF-IDF + BM25 retriever as the Q&A copilot)
over a demo ICD-10 + CPT catalog/guideline corpus -> predicted codes with
confidence, quoted evidence (with page numbers) and retrieval scores.

Guardrails:
- Only codes present in ``data/code_catalog.json`` can ever be predicted;
  the model cannot invent a code.
- Weak evidence produces a low-confidence flag, and a document with no
  supporting evidence at all abstains instead of guessing.
- This is a coding *assist* demo on synthetic data. A human coder must
  verify every code against the official code sets before real use.
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.pii import redact_pii
from app.rag import HybridRetriever, tokenize

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "code_catalog.json"

CODING_DISCLAIMER = (
    "Coding-assist demo on synthetic data only. Predicted ICD-10/CPT codes "
    "come from a small demo catalog and must be verified by a qualified "
    "human coder against the official code sets. Not medical advice."
)

# Confidence bands shown in the dashboard.
HIGH_CONFIDENCE = 0.65
PREDICT_THRESHOLD = 0.42


@dataclass
class CodeEntry:
    code: str
    type: str  # "ICD-10" | "CPT"
    description: str
    keywords: list[str] = field(default_factory=list)
    guideline: str = ""

    def as_dict(self) -> dict:
        return {"code": self.code, "type": self.type,
                "description": self.description,
                "keywords": self.keywords, "guideline": self.guideline}

    @property
    def corpus_text(self) -> str:
        return (f"{self.code} {self.type} {self.description}. "
                f"Synonyms and cues: {', '.join(self.keywords)}. "
                f"Guideline: {self.guideline}")


def load_catalog(path: Path = CATALOG_PATH) -> tuple[list[CodeEntry], str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = [CodeEntry(**item) for item in raw["codes"]]
    return entries, raw.get("disclaimer", "")


def extract_pdf_pages(data: bytes) -> list[str]:
    """Extract text per page with pypdf; raise a clear error otherwise."""
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PDF support needs the `pypdf` package (`pip install pypdf`)."
        ) from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except Exception as exc:  # corrupt / encrypted / not a PDF
        raise ValueError(f"Could not read this PDF: {exc}") from exc
    if not any(pages):
        raise ValueError(
            "No extractable text found in this PDF. Scanned-image PDFs need "
            "OCR first; no text was fabricated."
        )
    return pages


_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def evidence_units(pages: list[str]) -> list[dict]:
    """Split redacted pages into sentence/line units tagged with page no."""
    units: list[dict] = []
    for page_no, page in enumerate(pages, start=1):
        for line in page.splitlines():
            for sentence in _SENTENCE.split(line.strip()):
                sentence = sentence.strip(" -*\t")
                if len(sentence.split()) >= 3:
                    units.append({"page": page_no, "text": sentence})
    return units


class CodingPredictor:
    """RAG predictor: retrieve catalog codes for each evidence unit."""

    def __init__(self, entries: list[CodeEntry] | None = None) -> None:
        self.entries, self.catalog_disclaimer = (
            (entries, "") if entries is not None else load_catalog()
        )
        self.by_code = {e.code.upper(): e for e in self.entries}
        self.retriever = HybridRetriever()
        for entry in self.entries:
            self.retriever.add_document(entry.code, entry.corpus_text,
                                        modality="code_catalog")

    # -- catalog lookup ----------------------------------------------------
    def search_codes(self, query: str = "", code_type: str = "",
                     limit: int = 20) -> list[dict]:
        query = query.strip().lower()
        results = []
        for entry in self.entries:
            if code_type and entry.type.lower() != code_type.lower():
                continue
            if not query:
                score = 0.0
            elif entry.code.lower() == query:
                score = 100.0
            elif entry.code.lower().startswith(query):
                score = 50.0
            else:
                haystack = (entry.description + " " +
                            " ".join(entry.keywords)).lower()
                terms = tokenize(query)
                score = sum(1 for t in terms if t in haystack)
                if query in haystack:
                    score += 5
                if score == 0:
                    continue
            results.append((score, entry))
        results.sort(key=lambda pair: (-pair[0], pair[1].code))
        return [entry.as_dict() for _, entry in results[:limit]]

    def get_code(self, code: str) -> dict | None:
        entry = self.by_code.get(code.strip().upper())
        return entry.as_dict() if entry else None

    # -- prediction ---------------------------------------------------------
    def predict(self, pages: list[str], source_name: str = "document",
                max_predictions: int = 12) -> dict:
        redacted_pages, redactions = [], {}
        for page in pages:
            result = redact_pii(page)
            redacted_pages.append(result.text)
            for key, value in result.counts.items():
                redactions[key] = redactions.get(key, 0) + value

        full_text = "\n".join(redacted_pages)
        lowered = full_text.lower()
        units = evidence_units(redacted_pages)

        # Aggregate retrieval evidence per catalog code.
        per_code: dict[str, dict] = {}
        for unit in units:
            for hit in self.retriever.search(unit["text"], top_k=5):
                if hit.score < 0.08 or hit.coverage < 0.15:
                    continue
                code = hit.chunk.source
                bucket = per_code.setdefault(
                    code, {"best": 0.0, "tfidf": 0.0, "bm25": 0.0,
                           "evidence": []})
                if hit.score > bucket["best"]:
                    bucket.update(best=hit.score, tfidf=hit.tfidf_score,
                                  bm25=hit.bm25_score)
                if all(ev["text"] != unit["text"] for ev in bucket["evidence"]):
                    bucket["evidence"].append({
                        "page": unit["page"],
                        "text": unit["text"][:280],
                        "score": round(hit.score, 4),
                    })

        predictions = []
        for code, bucket in per_code.items():
            entry = self.by_code[code.upper()]
            phrase_hits = [kw for kw in entry.keywords
                           if len(kw) > 2 and kw.lower() in lowered]
            exact_code = code.lower() in lowered
            evidence = sorted(bucket["evidence"],
                              key=lambda ev: -ev["score"])[:2]
            confidence = (
                0.55 * bucket["best"]
                + 0.25 * min(len(phrase_hits) / 4, 1.0)
                + 0.20 * min(len(bucket["evidence"]) / 2, 1.0)
            )
            if exact_code:
                confidence = min(confidence + 0.15, 0.99)
            confidence = round(min(confidence, 0.98), 3)
            if confidence < PREDICT_THRESHOLD or not phrase_hits and not exact_code:
                continue
            predictions.append({
                "code": entry.code,
                "type": entry.type,
                "description": entry.description,
                "guideline": entry.guideline,
                "confidence": confidence,
                "confidence_label": ("high" if confidence >= HIGH_CONFIDENCE
                                     else "low - verify carefully"),
                "low_confidence": confidence < HIGH_CONFIDENCE,
                "matched_cues": phrase_hits[:5],
                "retrieval": {
                    "hybrid_score": round(bucket["best"], 4),
                    "tfidf_score": round(bucket["tfidf"], 4),
                    "bm25_score": round(bucket["bm25"], 4),
                },
                "evidence": evidence,
            })

        predictions.sort(key=lambda p: -p["confidence"])
        predictions = predictions[:max_predictions]
        return {
            "source_name": source_name,
            "pages": len(pages),
            "evidence_units": len(units),
            "pii_redactions": redactions,
            "redacted_excerpt": full_text[:1200],
            "predictions": predictions,
            "icd_predictions": [p for p in predictions if p["type"] == "ICD-10"],
            "cpt_predictions": [p for p in predictions if p["type"] == "CPT"],
            "abstained": not predictions,
            "abstention_reason": (
                "No catalog code had enough supporting evidence in this "
                "document; nothing was guessed." if not predictions else ""
            ),
            "catalog_disclaimer": self.catalog_disclaimer,
            "disclaimer": CODING_DISCLAIMER,
        }
