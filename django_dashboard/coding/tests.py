"""Django dashboard tests with the FastAPI client stubbed (no live server)."""
import json
from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse

from . import fastapi_client as client
from .models import AuditLog, CodingCase, Submission

PREDICTION = {
    "source_name": "sample_clinical_note.txt", "pages": 1,
    "abstained": False, "pii_redactions": {},
    "redacted_excerpt": "Type 2 diabetes mellitus on metformin.",
    "predictions": [{
        "code": "E11.9", "type": "ICD-10",
        "description": "Type 2 diabetes mellitus without complications",
        "confidence": 0.84, "low_confidence": False,
        "matched_cues": ["type 2 diabetes"],
        "retrieval": {"hybrid_score": 0.7},
        "evidence": [{"page": 1, "text": "Type 2 diabetes mellitus.",
                      "score": 0.7}],
    }],
}


class DashboardTests(TestCase):
    @patch("coding.views.client.stats",
           return_value={"submissions": 0, "catalog_codes": 35})
    def test_dashboard_loads_with_stats(self, _stats):
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "ICD-10 / CPT Coding Dashboard")
        self.assertContains(response, "SUBMIT")

    @patch("coding.views.client.stats",
           side_effect=client.FastAPIUnavailable("FastAPI offline"))
    def test_dashboard_shows_honest_offline_state(self, _stats):
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "FastAPI offline")


class PredictProxyTests(TestCase):
    @patch("coding.views.client.predict_text", return_value=PREDICTION)
    def test_predict_text_creates_case(self, _predict):
        response = self.client.post(
            reverse("api_predict"),
            data=json.dumps({"text": "diabetes note"}),
            content_type="application/json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["predictions"][0]["code"], "E11.9")
        case = CodingCase.objects.get()
        self.assertEqual(case.status, "predicted")
        self.assertTrue(AuditLog.objects.filter(action="predict").exists())

    @patch("coding.views.client.predict_text",
           side_effect=client.FastAPIUnavailable("down"))
    def test_predict_offline_returns_502_not_crash(self, _predict):
        response = self.client.post(
            reverse("api_predict"),
            data=json.dumps({"text": "diabetes note"}),
            content_type="application/json")
        self.assertEqual(response.status_code, 502)
        self.assertTrue(response.json()["fastapi_offline"])


class SearchProxyTests(TestCase):
    @patch("coding.views.client.search_codes",
           return_value={"codes": [{"code": "93000", "type": "CPT",
                                    "description": "ECG"}]})
    def test_code_search_proxy(self, mock_search):
        response = self.client.get(reverse("api_search_codes"),
                                   {"query": "ecg", "type": "CPT"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["codes"][0]["code"], "93000")
        mock_search.assert_called_once_with("ecg", "CPT")


class SubmitFlowTests(TestCase):
    def setUp(self):
        self.case = CodingCase.objects.create(
            source_name="note.pdf", status="predicted",
            predictions=PREDICTION["predictions"],
            redacted_excerpt=PREDICTION["redacted_excerpt"])
        self.payload = {
            "case_id": self.case.pk,
            "codes": [{"code": "E11.9", "type": "ICD-10",
                       "description": "Type 2 diabetes", "source": "predicted",
                       "confidence": 0.84}],
            "coder_notes": "verified p.1",
        }

    @patch("coding.views.client.submit",
           return_value={"receipt_id": "FA-TEST123", "status": "submitted"})
    def test_submit_saves_orm_and_fastapi_receipt(self, mock_submit):
        response = self.client.post(
            reverse("api_submit"), data=json.dumps(self.payload),
            content_type="application/json")
        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertEqual(body["status"], "submitted")
        self.assertEqual(body["fastapi_receipt_id"], "FA-TEST123")
        self.assertTrue(body["django_submission_id"].startswith("DJ-"))

        submission = Submission.objects.get()
        self.assertEqual(submission.status, "submitted")
        self.assertEqual(submission.fastapi_receipt_id, "FA-TEST123")
        self.case.refresh_from_db()
        self.assertEqual(self.case.status, "submitted")
        sent = mock_submit.call_args[0][0]
        self.assertEqual(sent["case_ref"], self.case.reference)
        self.assertEqual(sent["codes"][0]["code"], "E11.9")

    @patch("coding.views.client.submit",
           side_effect=client.FastAPIUnavailable("FastAPI down"))
    def test_submit_partial_failure_is_honest(self, _submit):
        response = self.client.post(
            reverse("api_submit"), data=json.dumps(self.payload),
            content_type="application/json")
        self.assertEqual(response.status_code, 207)
        self.assertEqual(response.json()["status"], "partial")
        submission = Submission.objects.get()  # Django row still saved
        self.assertEqual(submission.status, "partial")
        self.assertIn("FastAPI down", submission.error_detail)

    def test_submit_requires_at_least_one_code(self):
        response = self.client.post(
            reverse("api_submit"), data=json.dumps({"codes": []}),
            content_type="application/json")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(Submission.objects.count(), 0)
