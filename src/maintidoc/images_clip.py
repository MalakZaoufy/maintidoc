import json
import re
import time
import uuid
from functools import lru_cache
from pathlib import Path

import pymupdf
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer

from maintidoc.config import settings
from maintidoc.rbac import build_qdrant_filter, load_manifest
from maintidoc.schemas import DocumentMeta, UserProfile

CLIP_VECTOR_SIZE = 512
NAMESPACE_FIGURES = uuid.UUID("87654321-4321-8765-4321-876543218765")
FIGURE_CAPTION_RE = re.compile(r"^Figure\s+(\d+)\s*[:.]", re.IGNORECASE)


@lru_cache(maxsize=1)
def get_clip_image_model() -> SentenceTransformer:
    print(f"Chargement encodeur image CLIP : {settings.clip_image_model}...")
    return SentenceTransformer(settings.clip_image_model)


@lru_cache(maxsize=1)
def get_clip_text_model() -> SentenceTransformer:
    print(f"Chargement encodeur texte CLIP multilingue : {settings.clip_text_model}...")
    return SentenceTransformer(settings.clip_text_model)


def _make_qdrant_client() -> QdrantClient:
    if settings.qdrant_mode == "local":
        settings.resolved_qdrant_local_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(settings.resolved_qdrant_local_path))
    return QdrantClient(url=settings.qdrant_url)


def extract_figures_from_pdf(doc_meta: DocumentMeta, pdf_path: Path) -> list[dict]:
    settings.figures_dir.mkdir(parents=True, exist_ok=True)
    figures: list[dict] = []

    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            blocks = sorted(page.get_text("blocks"), key=lambda b: b[1])
            found_on_page = False

            # 1) Détection des figures via leur légende ("Figure 1:", "Figure 2:", ...)
            for blk in blocks:
                x0, y0, x1, y1, text, *_ = blk
                clean_caption = " ".join(text.split())
                match = FIGURE_CAPTION_RE.match(clean_caption)
                if not match:
                    continue

                fig_num = match.group(1)
                # Chercher le bas du dernier vrai paragraphe (>80 chars) situé au-dessus
                top_y = 30.0
                for prev in blocks:
                    if prev[3] < y0 and len(" ".join(prev[4].split())) > 80:
                        top_y = max(top_y, prev[3] + 6.0)

                clip_rect = pymupdf.Rect(
                    page.rect.x0 + 25,
                    top_y,
                    page.rect.x1 - 25,
                    min(page.rect.y1 - 20, y1 + 8),
                )
                if clip_rect.height < 80:
                    continue

                filename = f"{doc_meta.doc_id}_p{page_num}_fig{fig_num}.png"
                out_path = settings.figures_dir / filename
                page.get_pixmap(clip=clip_rect, dpi=200).save(out_path)

                fig_id = str(uuid.uuid5(NAMESPACE_FIGURES, f"{doc_meta.doc_id}:{doc_meta.version}:{filename}"))
                figures.append(
                    {
                        "figure_id": fig_id,
                        "doc_id": doc_meta.doc_id,
                        "title": doc_meta.title,
                        "version": doc_meta.version,
                        "status": doc_meta.status,
                        "allowed_roles": doc_meta.allowed_roles,
                        "page": page_num,
                        "caption": clean_caption,
                        "image_path": str(out_path),
                    }
                )
                found_on_page = True

            # 2) Fallback : images raster embarquées s'il n'y a pas de légende "Figure X:"
            if not found_on_page:
                for img_idx, img_info in enumerate(page.get_images(full=True), start=1):
                    xref = img_info[0]
                    base = doc.extract_image(xref)
                    if base.get("width", 0) < 150 or base.get("height", 0) < 150:
                        continue
                    ext = base.get("ext", "png")
                    filename = f"{doc_meta.doc_id}_p{page_num}_img{img_idx}.{ext}"
                    out_path = settings.figures_dir / filename
                    out_path.write_bytes(base["image"])

                    fig_id = str(uuid.uuid5(NAMESPACE_FIGURES, f"{doc_meta.doc_id}:{doc_meta.version}:{filename}"))
                    figures.append(
                        {
                            "figure_id": fig_id,
                            "doc_id": doc_meta.doc_id,
                            "title": doc_meta.title,
                            "version": doc_meta.version,
                            "status": doc_meta.status,
                            "allowed_roles": doc_meta.allowed_roles,
                            "page": page_num,
                            "caption": f"Image extraite page {page_num} ({doc_meta.title})",
                            "image_path": str(out_path),
                        }
                    )

    return figures


def index_figures() -> dict:
    start = time.perf_counter()
    all_figures: list[dict] = []

    for doc_meta in load_manifest():
        pdf_path = settings.data_raw_dir / doc_meta.file_path
        all_figures.extend(extract_figures_from_pdf(doc_meta, pdf_path))

    if not all_figures:
        return {"figures_indexed": 0, "duration_s": round(time.perf_counter() - start, 2)}

    # Encodage des images avec CLIP
    img_model = get_clip_image_model()
    pil_images = [Image.open(f["image_path"]).convert("RGB") for f in all_figures]
    vectors = img_model.encode(pil_images, normalize_embeddings=True).tolist()

    # Création de la collection Qdrant dédiée aux images + index RBAC
    client = _make_qdrant_client()
    existing = [c.name for c in client.get_collections().collections]
    if settings.qdrant_image_collection not in existing:
        client.create_collection(
            collection_name=settings.qdrant_image_collection,
            vectors_config=qmodels.VectorParams(
                size=CLIP_VECTOR_SIZE,
                distance=qmodels.Distance.COSINE,
            ),
        )
        if settings.qdrant_mode == "server":
            for field in ["allowed_roles", "doc_id", "status"]:
                client.create_payload_index(
                    collection_name=settings.qdrant_image_collection,
                    field_name=field,
                    field_schema=qmodels.PayloadSchemaType.KEYWORD,
                )

    points = [
        qmodels.PointStruct(id=fig["figure_id"], vector=vec, payload=fig)
        for fig, vec in zip(all_figures, vectors)
    ]
    client.upsert(collection_name=settings.qdrant_image_collection, points=points)

    return {
        "collection": settings.qdrant_image_collection,
        "figures_indexed": len(all_figures),
        "figures": [
            {"page": f["page"], "caption": f["caption"], "image_path": f["image_path"]}
            for f in all_figures
        ],
        "duration_s": round(time.perf_counter() - start, 2),
    }


def search_figures(
    query: str,
    user: UserProfile,
    top_k: int = 2,
    score_threshold: float = 0.20,
) -> list[dict]:
    """Recherche texte (FR/EN) -> images dans Qdrant via CLIP multilingue + filtre RBAC."""
    text_model = get_clip_text_model()
    query_vec = text_model.encode(query, normalize_embeddings=True).tolist()

    client = _make_qdrant_client()
    existing = [c.name for c in client.get_collections().collections]
    if settings.qdrant_image_collection not in existing:
        return []

    resp = client.query_points(
        collection_name=settings.qdrant_image_collection,
        query=query_vec,
        query_filter=build_qdrant_filter(user),
        limit=top_k,
        score_threshold=score_threshold,
    )
    return [
        {
            "doc_id": pt.payload.get("doc_id"),
            "title": pt.payload.get("title"),
            "page": pt.payload.get("page"),
            "caption": pt.payload.get("caption"),
            "image_path": pt.payload.get("image_path"),
            "score": round(float(pt.score), 4),
        }
        for pt in resp.points
    ]


if __name__ == "__main__":
    summary = index_figures()
    print("=== INDEXATION FIGURES CLIP TERMINÉE ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))