"""API tests — skipped cleanly when FastAPI is not installed."""
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health_and_documents():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["chunks_indexed"] > 0
    docs = client.get("/documents")
    assert docs.status_code == 200
    assert len(docs.json()["documents"]) >= 4


def test_ask_grounded_and_abstention():
    grounded = client.post("/ask", json={
        "question": "Why is metformin taken with food?"})
    assert grounded.status_code == 200
    assert grounded.json()["grounded"] is True
    assert grounded.json()["trace"]

    abstained = client.post("/ask", json={
        "question": "What is the quantum tunnelling rate in the lab?"})
    assert abstained.json()["grounded"] is False


def test_ingest_text_and_audio_transcript():
    response = client.post("/ingest/text", json={
        "source": "visit_transcript.txt",
        "text": "Transcript: the nurse explained inhaler technique for asthma.",
        "modality": "audio_transcript",
    })
    assert response.status_code == 200
    assert response.json()["chunks"] >= 1


def test_ingest_file_text_and_image_caption():
    text_file = client.post(
        "/ingest/file",
        files={"file": ("note.txt", b"Clinic opens at 8 in the morning.", "text/plain")},
    )
    assert text_file.status_code == 200
    assert text_file.json()["status"] == "indexed"

    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    image = client.post(
        "/ingest/file",
        files={"file": ("scan.png", png, "image/png")},
        data={"caption": "Photo of a discharge summary"},
    )
    assert image.status_code == 200
    assert image.json()["modality"] == "image"


def test_evaluate_endpoint():
    response = client.post("/evaluate", json={"top_k": 4})
    assert response.status_code == 200
    body = response.json()
    assert body["questions"] >= 15
    assert 0 <= body["recall_at_k"] <= 1


def test_run_approval_flow():
    asked = client.post("/ask", json={
        "question": "I have chest pain and difficulty breathing"})
    run_id = asked.json()["run_id"]
    assert asked.json()["needs_human_approval"] is True
    approved = client.post(f"/runs/{run_id}/approve")
    assert approved.status_code == 200
    assert approved.json()["approved"] is True
