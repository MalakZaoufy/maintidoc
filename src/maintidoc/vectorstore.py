import json
import time
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from maintidoc.config import settings

VECTOR_SIZE = 1024  # Dimension de sortie de BAAI/bge-m3


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    print(f"Chargement du modèle d'embeddings : {settings.embedding_model}...")
    return SentenceTransformer(settings.embedding_model)


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    if settings.qdrant_mode == "local":
        settings.resolved_qdrant_local_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(settings.resolved_qdrant_local_path))
    return QdrantClient(url=settings.qdrant_url)


def ensure_collection(client: QdrantClient) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if settings.qdrant_collection not in existing:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=qmodels.VectorParams(
                size=VECTOR_SIZE,
                distance=qmodels.Distance.COSINE,
            ),
        )
        # Index de payload pour des filtres RBAC/version ultra-rapides (mode serveur)
        if settings.qdrant_mode == "server":
            for field in ["allowed_roles", "doc_id", "equipment_family", "status", "version"]:
                client.create_payload_index(
                    collection_name=settings.qdrant_collection,
                    field_name=field,
                    field_schema=qmodels.PayloadSchemaType.KEYWORD,
                )


def index_chunks(batch_size: int = 16) -> dict:
    start = time.perf_counter()
    chunks_file = settings.data_processed_dir / "chunks.jsonl"
    if not chunks_file.exists():
        raise FileNotFoundError("Lancez d'abord : python -m maintidoc.ingestion")

    chunks = [json.loads(line) for line in chunks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    embedder = get_embedder()
    client = get_qdrant_client()
    ensure_collection(client)

    for i in tqdm(range(0, len(chunks), batch_size), desc="Indexation BGE-M3 -> Qdrant"):
        batch = chunks[i : i + batch_size]
        texts = [c["text"] for c in batch]
        vectors = embedder.encode(texts, normalize_embeddings=True).tolist()

        points = [
            qmodels.PointStruct(
                id=chunk["chunk_id"],
                vector=vec,
                payload=chunk,
            )
            for chunk, vec in zip(batch, vectors)
        ]
        client.upsert(collection_name=settings.qdrant_collection, points=points)

    count = client.count(collection_name=settings.qdrant_collection).count
    return {
        "collection": settings.qdrant_collection,
        "indexed_chunks": count,
        "duration_s": round(time.perf_counter() - start, 2),
    }


if __name__ == "__main__":
    result = index_chunks()
    print("=== INDEXATION QDRANT TERMINÉE ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))