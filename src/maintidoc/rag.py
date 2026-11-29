import time
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from maintidoc.config import settings
from maintidoc.images_clip import filter_figures_by_answer, search_figures
from maintidoc.rbac import build_qdrant_filter
from maintidoc.schemas import AskResponse, Citation, FigureCitation, LatencyInfo, UserProfile
from maintidoc.vectorstore import get_embedder, get_qdrant_client

NO_ACCESS_MSG = (
    "Les documents auxquels vous avez accès ne contiennent pas d'informations "
    "suffisantes pour répondre à cette question."
)


def retrieve_passages(
    question: str,
    user: UserProfile,
    top_k: int = 5,
    include_deprecated: bool = False,
) -> list[Citation]:
    embedder = get_embedder()
    client = get_qdrant_client()

    query_vector = embedder.encode(question, normalize_embeddings=True).tolist()
    access_filter = build_qdrant_filter(user, include_deprecated=include_deprecated)

    response = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        query_filter=access_filter,
        limit=top_k,
        score_threshold=settings.score_threshold,
    )

    citations: list[Citation] = []
    for pt in response.points:
        payload = pt.payload or {}
        citations.append(
            Citation(
                doc_id=payload.get("doc_id", "unknown"),
                title=payload.get("title", "Document"),
                version=payload.get("version", "1.0"),
                page=int(payload.get("page", 0)),
                score=round(float(pt.score), 4),
                extraction_method=payload.get("extraction_method", "pymupdf"),
                excerpt=payload.get("text", ""),
            )
        )
    return citations


def format_context(citations: list[Citation]) -> str:
    blocks = []
    for idx, c in enumerate(citations, start=1):
        blocks.append(
            f"[Source {idx}] {c.title} | v{c.version} | p.{c.page}\n"
            f"{c.excerpt}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_question(
    question: str,
    user: UserProfile,
    top_k: int | None = None,
    include_deprecated: bool = False,
) -> AskResponse:
    t0 = time.perf_counter()
    k = top_k or settings.retrieval_top_k

    # 1. Recherche vectorielle texte (BGE-M3) filtrée par RBAC dans Qdrant
    citations = retrieve_passages(
        question=question,
        user=user,
        top_k=k,
        include_deprecated=include_deprecated,
    )

    # 1b. Recherche texte -> figures (CLIP multilingue) filtrée par RBAC dans Qdrant
    raw_figures = search_figures(query=question, user=user, top_k=3) if citations else []
    figures = [FigureCitation(**f) for f in raw_figures]
    t_ret = time.perf_counter()

    # 2. Court-circuit anti-hallucination si aucun passage accessible/pertinent
    if not citations:
        return AskResponse(
            question=question,
            answer=NO_ACCESS_MSG,
            grounded=False,
            citations=[],
            figures=[],
            user_id=user.user_id,
            user_role=user.role,
            latency_ms=LatencyInfo(
                retrieval_ms=round((t_ret - t0) * 1000, 1),
                generation_ms=0.0,
                total_ms=round((t_ret - t0) * 1000, 1),
            ),
        )

    # 3. Génération via chaîne LangChain (LCEL) + Ollama Qwen
    system_prompt = settings.prompt_path.read_text(encoding="utf-8")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            (
                "human",
                "<context>\n{context}\n</context>\n\nQuestion : {question}",
            ),
        ]
    )
    llm = ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
        temperature=0.1,
    )
    chain = prompt | llm | StrOutputParser()
    answer_text = chain.invoke(
        {"context": format_context(citations), "question": question}
    )
    t_gen = time.perf_counter()

    answer_clean = answer_text.strip()
    aligned_figures = filter_figures_by_answer(answer_clean, figures)

    return AskResponse(
        question=question,
        answer=answer_clean,
        grounded=True,
        citations=citations,
        figures=aligned_figures,
        user_id=user.user_id,
        user_role=user.role,
        latency_ms=LatencyInfo(
            retrieval_ms=round((t_ret - t0) * 1000, 1),
            generation_ms=round((t_gen - t_ret) * 1000, 1),
            total_ms=round((t_gen - t0) * 1000, 1),
        ),
    )