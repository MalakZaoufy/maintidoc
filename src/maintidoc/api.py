import httpx
from fastapi import Depends, FastAPI, Header, HTTPException

from maintidoc.config import settings
from maintidoc.rag import answer_question
from maintidoc.rbac import get_accessible_documents, load_users
from maintidoc.schemas import (
    AskRequest,
    AskResponse,
    DocumentMeta,
    HealthResponse,
    UserProfile,
)
from maintidoc.vectorstore import get_qdrant_client
from maintidoc.agent_rag import answer_question_agentic

app = FastAPI(
    title="MAINTiDOC API — Étape 1",
    description="Assistant RAG documentaire sécurisé par RBAC avec citations vérifiables.",
    version="0.1.0",
)


def get_current_user(x_user_id: str | None = Header(default=None)) -> UserProfile:
    if not x_user_id:
        raise HTTPException(status_code=401, detail="Header X-User-Id manquant.")
    users = load_users()
    if x_user_id not in users:
        raise HTTPException(status_code=401, detail=f"Utilisateur inconnu : {x_user_id}")
    return users[x_user_id]


@app.get("/health", response_model=HealthResponse, tags=["Système"])
def health() -> HealthResponse:
    qdrant_ok = False
    indexed_chunks = 0
    indexed_figures = 0
    try:
        client = get_qdrant_client()
        existing = [c.name for c in client.get_collections().collections]
        if settings.qdrant_collection in existing:
            indexed_chunks = client.count(collection_name=settings.qdrant_collection).count
        if settings.qdrant_image_collection in existing:
            indexed_figures = client.count(collection_name=settings.qdrant_image_collection).count
        qdrant_ok = True
    except Exception:
        pass

    ollama_ok = False
    try:
        r = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3.0)
        ollama_ok = r.status_code == 200
    except Exception:
        pass

    return HealthResponse(
        status="ok" if (qdrant_ok and ollama_ok) else "degraded",
        qdrant_ok=qdrant_ok,
        indexed_chunks=indexed_chunks,
        indexed_figures=indexed_figures,
        ollama_ok=ollama_ok,
        llm_model=settings.llm_model,
    )


@app.get("/api/v1/users", response_model=list[UserProfile], tags=["Auth"])
def list_demo_users() -> list[UserProfile]:
    return list(load_users().values())


@app.get("/api/v1/documents", response_model=list[DocumentMeta], tags=["Documents"])
def list_documents(user: UserProfile = Depends(get_current_user)) -> list[DocumentMeta]:
    return get_accessible_documents(user)


@app.post("/api/v1/ask", response_model=AskResponse, tags=["RAG"])
def ask(
    payload: AskRequest,
    user: UserProfile = Depends(get_current_user),
) -> AskResponse:
    if payload.use_agent:
        return answer_question_agentic(
            question=payload.question,
            user=user,
            top_k=payload.top_k,
            include_deprecated=payload.include_deprecated,
        )
    return answer_question(
        question=payload.question,
        user=user,
        top_k=payload.top_k,
        include_deprecated=payload.include_deprecated,
    )