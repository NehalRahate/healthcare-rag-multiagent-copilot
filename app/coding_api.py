"""FastAPI router for the ICD-10 / CPT coding workflow (v2).

The Django dashboard is the user-facing app; this service owns PDF text
extraction, PII redaction, RAG code prediction, catalog search, and its
own SQLite submission store. Submissions are saved here *and* in Django's
ORM, so both systems hold a receipt (see README architecture).
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app import coding_db
from app.coding import CODING_DISCLAIMER, CodingPredictor, extract_pdf_pages
from app.config import settings
from app.pii import redact_pii

router = APIRouter(prefix="/coding", tags=["coding"])
predictor = CodingPredictor()


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status,
                         detail={"code": code, "message": message})


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class PredictTextRequest(BaseModel):
    text: str = Field(min_length=1)
    source_name: str = Field(default="pasted-text", min_length=1)


class SubmittedCode(BaseModel):
    code: str = Field(min_length=1)
    type: Literal["ICD-10", "CPT"]
    description: str = ""
    source: Literal["predicted", "manual"] = "predicted"
    confidence: float | None = Field(default=None, ge=0, le=1)


class SubmissionRequest(BaseModel):
    case_ref: str = ""
    source_name: str = ""
    coder_notes: str = ""
    codes: list[SubmittedCode] = Field(min_length=1)
    predictions: list[dict] = Field(default_factory=list)
    document_excerpt: str = ""


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
@router.post("/predict")
async def predict_pdf(file: UploadFile = File(...)) -> dict:
    """Upload a clinical PDF; get predicted ICD-10 + CPT codes with evidence."""
    filename = file.filename or "upload.pdf"
    if not filename.lower().endswith(".pdf"):
        raise _error(400, "pdf_required",
                     "Upload a PDF clinical document, or use "
                     "/coding/predict-text for pasted text.")
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise _error(413, "file_too_large",
                     f"Upload exceeds {settings.max_upload_mb} MB.")
    try:
        pages = extract_pdf_pages(data)
    except (ValueError, RuntimeError) as exc:
        raise _error(422, "pdf_unreadable", str(exc)) from exc
    return predictor.predict(pages, source_name=filename)


@router.post("/predict-text")
def predict_text(request: PredictTextRequest) -> dict:
    """Same prediction for pasted text (demo button / tests)."""
    return predictor.predict([request.text], source_name=request.source_name)


# --------------------------------------------------------------------------
# Catalog
# --------------------------------------------------------------------------
@router.get("/codes")
def search_codes(query: str = Query(default=""),
                 type: str = Query(default=""),
                 limit: int = Query(default=20, ge=1, le=50)) -> dict:
    if type and type.upper() not in {"ICD-10", "CPT"}:
        raise _error(400, "invalid_type", "type must be ICD-10 or CPT.")
    return {"codes": predictor.search_codes(query, type, limit),
            "catalog_disclaimer": predictor.catalog_disclaimer,
            "disclaimer": CODING_DISCLAIMER}


@router.get("/codes/{code}")
def get_code(code: str) -> dict:
    entry = predictor.get_code(code)
    if entry is None:
        raise _error(404, "code_not_in_catalog",
                     f"{code} is not in the demo catalog; no code was invented.")
    return {**entry, "disclaimer": CODING_DISCLAIMER}


# --------------------------------------------------------------------------
# Submissions + stats (SQLite)
# --------------------------------------------------------------------------
@router.post("/submissions", status_code=201)
def create_submission(request: SubmissionRequest) -> dict:
    unknown = [c.code for c in request.codes
               if predictor.get_code(c.code) is None]
    if unknown:
        raise _error(422, "unknown_codes",
                     f"Codes not in the demo catalog: {', '.join(unknown)}. "
                     "Only catalog codes can be submitted in this demo.")
    receipt = coding_db.insert_submission(
        case_ref=request.case_ref,
        source_name=request.source_name,
        coder_notes=redact_pii(request.coder_notes).text,
        codes=[c.model_dump() for c in request.codes],
        predictions=request.predictions,
        document_excerpt=redact_pii(request.document_excerpt).text,
    )
    return {**receipt, "disclaimer": CODING_DISCLAIMER}


@router.get("/submissions")
def list_submissions(limit: int = Query(default=50, ge=1, le=200)) -> dict:
    return {"submissions": coding_db.list_submissions(limit),
            "disclaimer": CODING_DISCLAIMER}


@router.get("/stats")
def coding_stats() -> dict:
    return {**coding_db.stats(),
            "catalog_codes": len(predictor.entries),
            "disclaimer": CODING_DISCLAIMER}
