from django.contrib import admin

from .models import AuditLog, CodingCase, Submission


@admin.register(CodingCase)
class CodingCaseAdmin(admin.ModelAdmin):
    list_display = ("id", "source_name", "status", "pages", "created_at")
    list_filter = ("status",)
    search_fields = ("source_name",)


@admin.register(Submission)
class SubmissionAdmin(admin.ModelAdmin):
    list_display = ("id", "case", "status", "fastapi_receipt_id", "created_at")
    list_filter = ("status",)


@admin.register(AuditLog)
class AuditLogAdmin(admin.ModelAdmin):
    list_display = ("id", "action", "created_at")
    list_filter = ("action",)
