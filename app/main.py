"""FastAPI backend: ingestion, multi-agent ask, documents, evaluation.

Run:  uvicorn app.main:app --reload   then open http://localhost:8000/
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.adapters import NullOCRAdapter
from app.agents import Orchestrator, public_result
from app.coding_api import router as coding_router
from app.config import DISCLAIMER, settings
from app.evaluation import evaluate
from app.multimodal import extract_upload
from app.pii import redact_pii
from app.rag import HybridRetriever
from app.seed import load_sample_documents

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Healthcare RAG Multi-Agent Copilot",
    description="Synthetic-data portfolio demo: hybrid RAG + multi-agent "
                "orchestration + multimodal ingestion. Not medical advice.",
    version="2.0.0",
)
app.include_router(coding_router)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

retriever = HybridRetriever()
orchestrator = Orchestrator(retriever)
ocr_adapter = NullOCRAdapter()
documents: list[dict] = load_sample_documents(retriever)


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class IngestTextRequest(BaseModel):
    source: str = Field(min_length=1, examples=["clinic_policy.txt"])
    text: str = Field(min_length=1)
    modality: Literal["text", "audio_transcript"] = "text"


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)


class EvaluateRequest(BaseModel):
    top_k: int = Field(default=4, ge=1, le=10)


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status,
                         detail={"code": code, "message": message})


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "documents": len(documents),
        "chunks_indexed": len(retriever.chunks),
        "llm_generation_enabled": orchestrator.generator.enabled,
        "qdrant_enabled": settings.use_qdrant,
        "disclaimer": DISCLAIMER,
    }


@app.get("/documents")
def list_documents() -> dict:
    return {"documents": documents, "chunks_indexed": len(retriever.chunks)}


@app.post("/ingest/text")
def ingest_text(request: IngestTextRequest) -> dict:
    redacted = redact_pii(request.text)
    chunks = retriever.add_document(request.source, redacted.text,
                                    modality=request.modality)
    record = {"source": request.source, "modality": request.modality,
              "chunks": chunks, "status": "indexed"}
    documents.append(record)
    return {**record, "pii_redactions": redacted.counts}


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...),
                      caption: str = Form(default="")) -> dict:
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise _error(413, "file_too_large",
                     f"Upload exceeds {settings.max_upload_mb} MB.")
    try:
        extracted = extract_upload(file.filename or "upload", data,
                                   caption=caption, ocr_adapter=ocr_adapter)
    except (ValueError, RuntimeError) as exc:
        raise _error(400, "unsupported_or_unreadable_file", str(exc)) from exc

    chunks = 0
    redactions: dict = {}
    if extracted.text:
        redacted = redact_pii(extracted.text)
        redactions = redacted.counts
        chunks = retriever.add_document(extracted.source, redacted.text,
                                        modality=extracted.modality)
    record = {"source": extracted.source, "modality": extracted.modality,
              "chunks": chunks, "status": extracted.status,
              "detail": extracted.detail}
    documents.append(record)
    return {**record, "pii_redactions": redactions}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    return public_result(orchestrator.run(request.question, top_k=request.top_k))


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    state = orchestrator.runs.get(run_id)
    if state is None:
        raise _error(404, "run_not_found", f"No run with id {run_id}.")
    return public_result(state)


@app.post("/runs/{run_id}/approve")
def approve_run(run_id: str) -> dict:
    """Human-in-the-loop checkpoint for flagged (escalation) runs."""
    state = orchestrator.approve(run_id)
    if state is None:
        raise _error(404, "run_not_found", f"No run with id {run_id}.")
    return public_result(state)


@app.post("/evaluate")
def run_evaluation(request: EvaluateRequest) -> dict:
    return evaluate(orchestrator, top_k=request.top_k)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
