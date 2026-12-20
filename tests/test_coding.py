"""v2 coding workflow: predictor, catalog search, PDF endpoint, DB, stats."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import coding_db
from app.coding import CodingPredictor, extract_pdf_pages
from app.main import app
from scripts.make_sample_pdf import make_pdf_bytes

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = (ROOT / "data" / "sample_clinical_note.txt").read_text("utf-8")
client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setenv("CODING_DB_PATH", str(tmp_path / "coding.db"))


def test_sample_note_predicts_expected_icd_and_cpt_with_evidence():
    result = CodingPredictor().predict([SAMPLE], "sample")
    codes = {p["code"] for p in result["predictions"]}
    assert {"E11.9", "I10"} <= codes                 # diagnoses
    assert {"99213", "93000", "85025"} <= codes      # procedures
    assert not result["abstained"]
    for prediction in result["predictions"]:
        assert prediction["evidence"], prediction["code"]
        assert prediction["evidence"][0]["page"] == 1
        assert 0 < prediction["confidence"] <= 1
        assert prediction["retrieval"]["hybrid_score"] > 0


def test_unrelated_document_abstains_and_invents_nothing():
    result = CodingPredictor().predict(
        ["The cafeteria menu lists soup, sandwiches and fruit juice today."])
    assert result["abstained"] is True
    assert result["predictions"] == []


def test_pii_is_redacted_before_prediction_output():
    result = CodingPredictor().predict(
        ["Patient email john.doe@example.com has type 2 diabetes mellitus "
         "on metformin. MRN: ABC12345."])
    assert "john.doe@example.com" not in result["redacted_excerpt"]
    assert "ABC12345" not in result["redacted_excerpt"]
    assert result["pii_redactions"]


def test_code_search_and_lookup_endpoints():
    found = client.get("/coding/codes", params={"query": "ecg"}).json()
    assert found["codes"][0]["code"] == "93000"
    icd_only = client.get("/coding/codes",
                          params={"query": "diabetes", "type": "ICD-10"}).json()
    assert icd_only["codes"] and all(
        c["type"] == "ICD-10" for c in icd_only["codes"])
    assert client.get("/coding/codes/E11.9").status_code == 200
    assert client.get("/coding/codes/ZZZZ").status_code == 404
    assert client.get("/coding/codes",
                      params={"type": "bogus"}).status_code == 400


def test_predict_text_endpoint():
    response = client.post("/coding/predict-text",
                           json={"text": SAMPLE, "source_name": "sample"})
    assert response.status_code == 200
    body = response.json()
    assert {p["code"] for p in body["icd_predictions"]} >= {"E11.9", "I10"}
    assert {p["code"] for p in body["cpt_predictions"]} >= {"99213", "93000"}


def test_pdf_predict_endpoint_with_real_generated_pdf():
    pdf = make_pdf_bytes(SAMPLE)
    assert extract_pdf_pages(pdf)  # extraction itself works
    response = client.post(
        "/coding/predict",
        files={"file": ("note.pdf", pdf, "application/pdf")})
    assert response.status_code == 200
    codes = {p["code"] for p in response.json()["predictions"]}
    assert {"E11.9", "99213"} <= codes
    # Non-PDF and corrupt PDF are honest errors, not crashes.
    assert client.post("/coding/predict", files={
        "file": ("note.txt", b"hello", "text/plain")}).status_code == 400
    assert client.post("/coding/predict", files={
        "file": ("note.pdf", b"not a pdf", "application/pdf")}
    ).status_code == 422


def test_submission_db_round_trip_and_stats():
    payload = {
        "case_ref": "DJ-CASE-1", "source_name": "note.pdf",
        "coder_notes": "verified",
        "codes": [
            {"code": "E11.9", "type": "ICD-10", "confidence": 0.84},
            {"code": "99213", "type": "CPT", "confidence": 0.85},
        ],
        "document_excerpt": "contact a@b.com about diabetes",
    }
    created = client.post("/coding/submissions", json=payload)
    assert created.status_code == 201
    receipt = created.json()["receipt_id"]
    assert receipt.startswith("FA-")

    listed = client.get("/coding/submissions").json()["submissions"]
    assert listed[0]["id"] == receipt
    assert "a@b.com" not in listed[0]["document_excerpt"]  # redacted

    stats = client.get("/coding/stats").json()
    assert stats["submissions"] == 1
    assert stats["codes_submitted"] == 2
    assert stats["icd_codes"] == 1 and stats["cpt_codes"] == 1
    assert stats["avg_confidence"] == pytest.approx(0.845)


def test_submission_rejects_unknown_codes():
    response = client.post("/coding/submissions", json={
        "codes": [{"code": "X99.99", "type": "ICD-10"}]})
    assert response.status_code == 422


def test_coding_db_direct_round_trip():
    receipt = coding_db.insert_submission(
        case_ref="DJ-CASE-9", source_name="x.pdf", coder_notes="",
        codes=[{"code": "I10", "type": "ICD-10"}], predictions=[],
        document_excerpt="hypertension")
    assert coding_db.list_submissions()[0]["id"] == receipt["receipt_id"]
    assert coding_db.stats()["codes_submitted"] == 1
