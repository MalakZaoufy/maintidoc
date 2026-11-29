import json
import re
import time
import uuid
from pathlib import Path

import pymupdf  # PyMuPDF
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image
from rapidocr import RapidOCR

from maintidoc.config import settings
from maintidoc.rbac import load_manifest
from maintidoc.schemas import DocumentMeta

NAMESPACE_MAINTIDOC = uuid.UUID("12345678-1234-5678-1234-567812345678")
_ocr_engine: RapidOCR | None = None


def get_ocr_engine() -> RapidOCR:
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    return _ocr_engine


def clean_text(text: str) -> str:
    # Recoller les mots coupés par un tiret en fin de ligne
    text = re.sub(r"-\s*\n\s*", "", text)
    # Normaliser les retours ligne et espaces
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_page_with_ocr(page: pymupdf.Page) -> str:
    pix = page.get_pixmap(dpi=220)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    result = get_ocr_engine()(np.array(img))
    if not result or not getattr(result, "txts", None):
        return ""
    return clean_text("\n".join(result.txts))

def extract_page_tables_markdown(page: pymupdf.Page) -> list[str]:
    tables_md: list[str] = []
    try:
        found = page.find_tables(
            vertical_strategy="text",
            horizontal_strategy="lines",
        )
        for tab in found.tables:
            if tab.row_count >= 3 and tab.col_count >= 2:
                md = tab.to_markdown().strip()
                if md and len(md) > 40:
                    tables_md.append(md)
    except Exception:
        pass
    return tables_md

def extract_pdf_pages(pdf_path: Path, min_chars_before_ocr: int = 50) -> list[dict]:
    pages_data: list[dict] = []
    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1  # Numérotation humaine (commence à 1)
            raw_text = clean_text(page.get_text("text"))
            method = "pymupdf"

            # Si très peu de texte et présence d'images => page scannée => OCR local
            if len(raw_text) < min_chars_before_ocr and len(page.get_images()) > 0:
                ocr_text = extract_page_with_ocr(page)
                if ocr_text:
                    raw_text = ocr_text
                    method = "ocr"

            if raw_text:
                pages_data.append(
                    {
                        "page": page_num,
                        "text": raw_text,
                        "extraction_method": method,
                    }
                )
            for tbl_md in extract_page_tables_markdown(page):
                pages_data.append(
                    {
                        "page": page_num,
                        "text": f"[TABLEAU - Page {page_num}]\n{tbl_md}",
                        "extraction_method": "pymupdf_table",
                    }
                )
    return pages_data


def chunk_document(doc_meta: DocumentMeta, pages_data: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=180,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[dict] = []
    for item_idx, p in enumerate(pages_data):
        parts = splitter.split_text(p["text"])
        for chunk_idx, part in enumerate(parts):
            # ID déterministe unique par page, méthode (texte vs tableau) et chunk
            stable_key = (
                f"{doc_meta.doc_id}:{doc_meta.version}:p{p['page']}:"
                f"{p['extraction_method']}:{item_idx}:c{chunk_idx}"
            )
            chunk_id = str(uuid.uuid5(NAMESPACE_MAINTIDOC, stable_key))
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_meta.doc_id,
                    "title": doc_meta.title,
                    "file_name": doc_meta.file_path,
                    "equipment_family": doc_meta.equipment_family,
                    "version": doc_meta.version,
                    "status": doc_meta.status,
                    "access_level": doc_meta.access_level,
                    "allowed_roles": doc_meta.allowed_roles,
                    "language": doc_meta.language,
                    "page": p["page"],
                    "chunk_index": chunk_idx,
                    "extraction_method": p["extraction_method"],
                    "text": part,
                }
            )
    return chunks


def run_ingestion() -> dict:
    start = time.perf_counter()
    settings.data_processed_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    all_chunks: list[dict] = []
    total_pages = 0
    ocr_pages = 0
    tables_extracted = 0

    for doc_meta in manifest:
        pdf_path = settings.data_raw_dir / doc_meta.file_path
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF introuvable : {pdf_path}")

        pages = extract_pdf_pages(pdf_path)
        total_pages += sum(1 for p in pages if p["extraction_method"] != "pymupdf_table")
        ocr_pages += sum(1 for p in pages if p["extraction_method"] == "ocr")
        tables_extracted += sum(1 for p in pages if p["extraction_method"] == "pymupdf_table")
        all_chunks.extend(chunk_document(doc_meta, pages))

    output_jsonl = settings.data_processed_dir / "chunks.jsonl"
    with output_jsonl.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    report = {
        "documents_processed": len(manifest),
        "total_pages_extracted": total_pages,
        "ocr_pages": ocr_pages,
        "tables_extracted": tables_extracted,
        "total_chunks": len(all_chunks),
        "duration_s": round(time.perf_counter() - start, 2),
        "output_file": str(output_jsonl),
    }
    (settings.data_processed_dir / "ingestion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    summary = run_ingestion()
    print("=== INGESTION TERMINÉE ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))