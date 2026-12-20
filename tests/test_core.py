from app.multimodal import extract_upload
from app.pii import redact_pii
from app.rag import HybridRetriever, chunk_text
from app.seed import load_sample_documents


def make_retriever() -> HybridRetriever:
    retriever = HybridRetriever()
    load_sample_documents(retriever)
    return retriever


def test_chunk_overlap():
    chunks = chunk_text(" ".join(f"w{i}" for i in range(60)), chunk_size=20, overlap=5)
    assert chunks[0].split()[-5:] == chunks[1].split()[:5]


def test_pii_redaction():
    result = redact_pii(
        "Email jane.doe@example.com, call 555-123-4567 or 9876543210, MRN: ABC12345"
    )
    assert "jane.doe@example.com" not in result.text
    assert "555-123-4567" not in result.text
    assert "9876543210" not in result.text
    assert "ABC12345" not in result.text
    assert result.total >= 4


def test_hybrid_retrieval_finds_prior_auth():
    retriever = make_retriever()
    hits = retriever.search("How long does a standard prior authorization decision take?")
    assert hits
    assert hits[0].chunk.source == "prior_authorization_policy.txt"
    assert hits[0].score > 0
    assert hits[0].bm25_score > 0


def test_exact_code_retrieval():
    retriever = make_retriever()
    hits = retriever.search("ICD-10 code E11.9 diabetes")
    assert hits[0].chunk.source in {
        "diabetes_education.txt", "prior_authorization_policy.txt"}


def test_image_without_caption_is_honest():
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    result = extract_upload("scan.png", png)
    assert result.status == "awaiting_ocr"
    assert result.text == ""


def test_image_with_caption_is_indexable():
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    result = extract_upload("scan.png", png, caption="Discharge summary photo")
    assert result.status == "indexed"
    assert "Discharge summary" in result.text


def test_unsupported_file_rejected():
    try:
        extract_upload("evil.exe", b"MZ")
    except ValueError as exc:
        assert "Unsupported" in str(exc)
    else:
        raise AssertionError("expected ValueError")
