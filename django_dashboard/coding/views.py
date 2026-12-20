"""Dashboard + AJAX proxy views.

Data flow (Nehal's workflow):
  upload PDF -> Django -> FastAPI (extract, redact, RAG-predict ICD/CPT)
  -> dashboard review (accept/reject/search/add) -> Submit
  -> saved in Django ORM *and* FastAPI SQLite, both receipt IDs shown.
"""
from __future__ import annotations

import json
from pathlib import Path

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from . import fastapi_client as client
from .models import AuditLog, CodingCase, Submission

SAMPLE_NOTE_PATH = (Path(__file__).resolve().parents[2]
                    / "data" / "sample_clinical_note.txt")


def _sample_note() -> str:
    try:
        return SAMPLE_NOTE_PATH.read_text(encoding="utf-8")
    except OSError:
        return ("Established patient office visit. Type 2 diabetes mellitus "
                "on metformin, hypertension on amlodipine. ECG performed. "
                "Complete blood count and HbA1c ordered.")


def _django_stats() -> dict:
    submissions = Submission.objects.all()
    codes = [code for sub in submissions for code in sub.codes]
    confidences = [c["confidence"] for c in codes
                   if isinstance(c.get("confidence"), (int, float))]
    return {
        "cases_coded": CodingCase.objects.count(),
        "submissions": submissions.count(),
        "codes_submitted": len(codes),
        "pending_review": CodingCase.objects.filter(status="predicted").count(),
        "avg_confidence": (round(sum(confidences) / len(confidences), 3)
                           if confidences else None),
    }


def _history(limit: int = 20) -> list[dict]:
    return [{
        "id": sub.reference,
        "case_ref": sub.case.reference if sub.case else "",
        "status": sub.status,
        "fastapi_receipt_id": sub.fastapi_receipt_id,
        "codes": [c.get("code") for c in sub.codes],
        "coder_notes": sub.coder_notes,
        "created_at": sub.created_at.strftime("%Y-%m-%d %H:%M"),
    } for sub in Submission.objects.select_related("case")[:limit]]


def dashboard(request):
    fastapi_stats, fastapi_error = None, ""
    try:
        fastapi_stats = client.stats()
    except client.FastAPIUnavailable as exc:
        fastapi_error = str(exc)
    return render(request, "coding/dashboard.html", {
        "stats": _django_stats(),
        "fastapi_stats": fastapi_stats,
        "fastapi_error": fastapi_error,
        "history": _history(),
        "sample_note": _sample_note(),
    })


@require_POST
def api_predict(request):
    """Forward an uploaded PDF (or pasted/sample text) to FastAPI."""
    try:
        if request.FILES.get("file"):
            upload = request.FILES["file"]
            result = client.predict_pdf(upload.name, upload.read())
        else:
            payload = json.loads(request.body or "{}")
            text = (payload.get("text") or "").strip()
            if not text:
                return JsonResponse(
                    {"error": "Upload a PDF or provide text to predict from."},
                    status=400)
            result = client.predict_text(
                text, payload.get("source_name", "pasted-text"))
    except client.FastAPIUnavailable as exc:
        return JsonResponse({"error": str(exc), "fastapi_offline": True},
                            status=502)
    except (ValueError, json.JSONDecodeError):
        return JsonResponse({"error": "Invalid request body."}, status=400)

    case = CodingCase.objects.create(
        source_name=result.get("source_name", "document"),
        status="abstained" if result.get("abstained") else "predicted",
        pages=result.get("pages", 1),
        predictions=result.get("predictions", []),
        redacted_excerpt=result.get("redacted_excerpt", ""),
        pii_redactions=result.get("pii_redactions", {}),
    )
    AuditLog.objects.create(action="predict", detail={
        "case": case.reference, "source": case.source_name,
        "predictions": len(case.predictions)})
    return JsonResponse({**result, "case_id": case.pk,
                         "case_ref": case.reference,
                         "stats": _django_stats()})


@require_GET
def api_search_codes(request):
    try:
        result = client.search_codes(request.GET.get("query", ""),
                                     request.GET.get("type", ""))
    except client.FastAPIUnavailable as exc:
        return JsonResponse({"error": str(exc), "fastapi_offline": True},
                            status=502)
    return JsonResponse(result)


@require_POST
def api_submit(request):
    """Save accepted codes in Django ORM, then mirror to FastAPI SQLite."""
    try:
        payload = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON body."}, status=400)
    codes = payload.get("codes") or []
    if not codes:
        return JsonResponse(
            {"error": "Accept or add at least one ICD/CPT code before "
                      "submitting."}, status=400)

    case = None
    if payload.get("case_id"):
        case = CodingCase.objects.filter(pk=payload["case_id"]).first()
    submission = Submission.objects.create(
        case=case, codes=codes,
        coder_notes=(payload.get("coder_notes") or "").strip(),
        status="pending")
    AuditLog.objects.create(action="submit_started", detail={
        "submission": submission.reference, "codes": len(codes)})

    fastapi_error = ""
    try:
        receipt = client.submit({
            "case_ref": case.reference if case else "",
            "source_name": case.source_name if case else "manual-entry",
            "coder_notes": submission.coder_notes,
            "codes": codes,
            "predictions": case.predictions if case else [],
            "document_excerpt": case.redacted_excerpt if case else "",
        })
        submission.fastapi_receipt_id = receipt.get("receipt_id", "")
        submission.status = "submitted"
    except client.FastAPIUnavailable as exc:
        # Honest partial failure: Django row exists, FastAPI mirror does not.
        submission.status = "partial"
        submission.error_detail = str(exc)
        fastapi_error = str(exc)
    submission.save(update_fields=["fastapi_receipt_id", "status",
                                   "error_detail"])
    if case and submission.status == "submitted":
        case.status = "submitted"
        case.save(update_fields=["status", "updated_at"])
    AuditLog.objects.create(action="submit_finished", detail={
        "submission": submission.reference, "status": submission.status,
        "fastapi_receipt_id": submission.fastapi_receipt_id})

    return JsonResponse({
        "django_submission_id": submission.reference,
        "fastapi_receipt_id": submission.fastapi_receipt_id or None,
        "status": submission.status,
        "message": ("Saved in Django DB and FastAPI DB."
                    if submission.status == "submitted" else
                    "Saved in Django DB only - FastAPI save failed. "
                    "Start FastAPI and resubmit to mirror it."),
        "fastapi_error": fastapi_error,
        "stats": _django_stats(),
        "history": _history(),
    }, status=201 if submission.status == "submitted" else 207)


@require_GET
def api_stats(request):
    fastapi_stats, fastapi_error = None, ""
    try:
        fastapi_stats = client.stats()
    except client.FastAPIUnavailable as exc:
        fastapi_error = str(exc)
    return JsonResponse({"django": _django_stats(),
                         "fastapi": fastapi_stats,
                         "fastapi_error": fastapi_error,
                         "history": _history()})
