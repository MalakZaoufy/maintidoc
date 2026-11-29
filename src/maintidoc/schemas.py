from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    user_id: str
    display_name: str
    role: str
    description: str = ""


class DocumentMeta(BaseModel):
    doc_id: str
    file_path: str
    title: str
    equipment_family: str
    version: str
    status: str
    access_level: str
    allowed_roles: list[str]
    language: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Question technique de l'utilisateur")
    top_k: int = Field(default=5, ge=1, le=10)
    include_deprecated: bool = False
    use_agent: bool = True

class Citation(BaseModel):
    doc_id: str
    title: str
    version: str
    page: int
    score: float
    extraction_method: str
    excerpt: str


class FigureCitation(BaseModel):
    doc_id: str
    title: str
    page: int
    caption: str
    image_path: str
    score: float


class LatencyInfo(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class AskResponse(BaseModel):
    question: str
    answer: str
    grounded: bool
    citations: list[Citation]
    figures: list[FigureCitation] = []
    tools_used: list[str] = []
    user_id: str
    user_role: str
    latency_ms: LatencyInfo


class HealthResponse(BaseModel):
    status: str
    qdrant_ok: bool
    indexed_chunks: int
    indexed_figures: int = 0
    ollama_ok: bool
    llm_model: str