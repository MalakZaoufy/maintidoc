from fastapi.testclient import TestClient

from maintidoc.api import app
from maintidoc.ingestion import clean_text, extract_pdf_pages
from maintidoc.config import settings
from maintidoc.rbac import build_qdrant_filter, load_users

client = TestClient(app)


def test_clean_text_removes_hyphenation():
    raw = "transduc-\ntion   models\n\n\nline2"
    assert clean_text(raw) == "transduction models\n\nline2"


def test_pdf_extraction_has_11_pages():
    pdf_path = settings.data_raw_dir / "attention_is_all_you_need.pdf"
    items = extract_pdf_pages(pdf_path)
    text_pages = [p for p in items if p["extraction_method"] != "pymupdf_table"]
    table_items = [p for p in items if p["extraction_method"] == "pymupdf_table"]
    assert len(text_pages) == 11
    assert len(table_items) >= 2
    assert text_pages[0]["page"] == 1
    assert "Transformer" in text_pages[0]["text"]


def test_rbac_filter_contains_user_role():
    users = load_users()
    qfilter = build_qdrant_filter(users["guest_01"])
    values = [c.match.value for c in qfilter.must]
    assert "guest" in values
    assert "active" in values


def test_api_rejects_missing_user_header():
    resp = client.post("/api/v1/ask", json={"question": "What is a Transformer?"})
    assert resp.status_code == 401


def test_api_blocks_guest_user():
    resp = client.post(
        "/api/v1/ask",
        headers={"X-User-Id": "guest_01"},
        json={"question": "What is Scaled Dot-Product Attention?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["grounded"] is False
    assert body["citations"] == []


def test_api_authorized_user_gets_verifiable_citation():
    resp = client.post(
        "/api/v1/ask",
        headers={"X-User-Id": "tech_01"},
        json={"question": "How many layers N are in the Transformer encoder and decoder?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["grounded"] is True
    assert len(body["citations"]) >= 1
    assert any(c["page"] in (2, 3) for c in body["citations"])