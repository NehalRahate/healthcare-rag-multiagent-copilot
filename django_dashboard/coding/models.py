"""Django ORM models for the coding dashboard.

A CodingCase is created when a PDF/text is sent to FastAPI for RAG
prediction. A Submission is created when the coder clicks Submit; it is
saved here first, then mirrored to FastAPI's SQLite store. If the FastAPI
save fails the submission is honestly marked ``partial`` (Django-only)
instead of pretending both saves happened. Only PII-redacted excerpts are
stored — never raw document text.
"""
from django.db import models


class CodingCase(models.Model):
    STATUS_CHOICES = [
        ("predicted", "Predicted - pending review"),
        ("submitted", "Submitted"),
        ("abstained", "Abstained - no confident codes"),
    ]

    source_name = models.CharField(max_length=255)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES,
                              default="predicted")
    pages = models.PositiveIntegerField(default=1)
    predictions = models.JSONField(default=list)      # FastAPI prediction dicts
    redacted_excerpt = models.TextField(blank=True)   # PII-redacted only
    pii_redactions = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Case #{self.pk} {self.source_name} ({self.status})"

    @property
    def reference(self) -> str:
        return f"DJ-CASE-{self.pk}"


class Submission(models.Model):
    STATUS_CHOICES = [
        ("pending", "Pending FastAPI save"),
        ("submitted", "Saved in Django + FastAPI"),
        ("partial", "Saved in Django only - FastAPI save failed"),
    ]

    case = models.ForeignKey(CodingCase, null=True, blank=True,
                             on_delete=models.SET_NULL,
                             related_name="submissions")
    codes = models.JSONField(default=list)  # accepted ICD/CPT code dicts
    coder_notes = models.TextField(blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES,
                              default="pending")
    fastapi_receipt_id = models.CharField(max_length=64, blank=True)
    error_detail = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Submission #{self.pk} ({self.status}, {len(self.codes)} codes)"

    @property
    def reference(self) -> str:
        return f"DJ-{self.pk}"


class AuditLog(models.Model):
    action = models.CharField(max_length=64)
    detail = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.action} @ {self.created_at:%Y-%m-%d %H:%M:%S}"
