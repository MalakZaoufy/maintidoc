import time
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from maintidoc.config import settings
from maintidoc.images_clip import filter_figures_by_answer, search_figures
from maintidoc.rag import NO_ACCESS_MSG, answer_question, format_context, retrieve_passages
from maintidoc.rbac import get_accessible_documents
from maintidoc.schemas import AskResponse, Citation, FigureCitation, LatencyInfo, UserProfile

AGENT_SYSTEM_PROMPT = """Tu es MAINTiDOC, un assistant technique agentique.
Tu disposes d'outils de recherche sécurisés :
- `search_document_text` : cherche dans le texte et les tableaux des PDF autorisés (BGE-M3).
- `search_document_figures` : cherche les schémas et figures pertinents (CLIP).
- `list_accessible_documents` : liste les documents que l'utilisateur a le droit de consulter.

RÈGLES STRICTES :
1. Pour toute question technique sur un document, commence TOUJOURS par appeler `search_document_text` (et `search_document_figures` si la question mentionne une figure, un schéma ou une architecture).
2. Pour savoir quels documents sont disponibles, appelle `list_accessible_documents`.
3. Réponds en français UNIQUEMENT à partir des résultats retournés par tes outils.
4. Cite tes sources avec le format [Titre | vVersion | p.X].
5. Si les outils ne retournent aucun passage autorisé, réponds exactement :
   "Les documents auxquels vous avez accès ne contiennent pas d'informations suffisantes pour répondre à cette question."
"""


def answer_question_agentic(
    question: str,
    user: UserProfile,
    top_k: int | None = None,
    include_deprecated: bool = False,
    max_steps: int = 3,
) -> AskResponse:
    t0 = time.perf_counter()
    k = top_k or settings.retrieval_top_k

    # Pré-contrôle RBAC rapide : si l'utilisateur n'a accès à aucun document, blocage immédiat
    if not get_accessible_documents(user):
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        return AskResponse(
            question=question,
            answer=NO_ACCESS_MSG,
            grounded=False,
            citations=[],
            figures=[],
            tools_used=["rbac_precheck_blocked"],
            user_id=user.user_id,
            user_role=user.role,
            latency_ms=LatencyInfo(retrieval_ms=elapsed, generation_ms=0.0, total_ms=elapsed),
        )

    collected_citations: list[Citation] = []
    collected_figures: list[FigureCitation] = []
    tools_used: list[str] = []

    @tool
    def search_document_text(query: str) -> str:
        """Recherche les passages texte et tableaux pertinents dans les PDF autorisés."""
        tools_used.append("search_document_text")
        found = retrieve_passages(
            question=query,
            user=user,
            top_k=k,
            include_deprecated=include_deprecated,
        )
        collected_citations.extend(found)
        if not found:
            return "Aucun passage pertinent trouvé dans les documents autorisés."
        return format_context(found)

    @tool
    def search_document_figures(query: str) -> str:
        """Recherche les figures et schémas pertinents via CLIP dans les PDF autorisés, avec le texte explicatif associé."""
        tools_used.append("search_document_figures")
        raw_figs = search_figures(query=query, user=user, top_k=3)
        figs = [FigureCitation(**f) for f in raw_figs]
        collected_figures.extend(figs)

        # Enrichir avec les passages textuels explicatifs correspondants (évite une réponse vide)
        related_text = retrieve_passages(
            question=query,
            user=user,
            top_k=min(k, 4),
            include_deprecated=include_deprecated,
        )
        if related_text:
            tools_used.append("search_document_text")
            collected_citations.extend(related_text)

        parts = []
        if figs:
            parts.append(
                "Figures retrouvées via CLIP :\n"
                + "\n".join(
                    f"- Page {f.page} : {f.caption} (score CLIP {f.score})" for f in figs
                )
            )
        if related_text:
            parts.append("Passages textuels explicatifs :\n" + format_context(related_text))
        return "\n\n".join(parts) if parts else "Aucune figure ni passage pertinent trouvé."

    @tool
    def list_accessible_documents() -> str:
        """Liste les documents techniques accessibles pour l'utilisateur courant."""
        tools_used.append("list_accessible_documents")
        docs = get_accessible_documents(user)
        if not docs:
            return "Aucun document accessible."
        return "\n".join(
            f"- {d.doc_id} : {d.title} (v{d.version}, statut={d.status})" for d in docs
        )

    tools = [search_document_text, search_document_figures, list_accessible_documents]
    tool_map = {t.name: t for t in tools}

    llm = ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
        temperature=0.1,
    )
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(content=AGENT_SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]

    t_ret_end = t0
    final_answer = ""

    # Boucle agentique LangChain (Tool Calling)
    for _ in range(max_steps):
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

        if not ai_msg.tool_calls:
            final_answer = str(ai_msg.content).strip()
            break

        for tc in ai_msg.tool_calls:
            name = tc["name"]
            args = tc.get("args", {})
            tool_fn = tool_map.get(name)
            if tool_fn is None:
                obs = f"Outil inconnu : {name}"
            else:
                try:
                    obs = tool_fn.invoke(args)
                except Exception as exc:
                    obs = f"Erreur outil {name} : {exc}"
            messages.append(ToolMessage(content=str(obs), tool_call_id=tc["id"]))
        t_ret_end = time.perf_counter()

    # Filet de sécurité anti-hallucination (si le petit LLM 3B n'a appelé aucun outil)
    if not tools_used:
        fallback = answer_question(
            question=question,
            user=user,
            top_k=k,
            include_deprecated=include_deprecated,
        )
        fallback.tools_used = ["fallback_rag_chain"]
        return fallback

    # Si la boucle atteint max_steps sans réponse finale, on demande une synthèse finale
    if not final_answer:
        final_msg = llm.invoke(messages)
        final_answer = str(final_msg.content).strip()

    # Dédupliquer citations/figures tout en gardant l'ordre
    seen_c = set()
    unique_citations = []
    for c in collected_citations:
        key = (c.doc_id, c.page, c.excerpt[:60])
        if key not in seen_c:
            seen_c.add(key)
            unique_citations.append(c)

    seen_f = set()
    unique_figures = []
    for f in collected_figures:
        if f.image_path not in seen_f:
            seen_f.add(f.image_path)
            unique_figures.append(f)

    # Ne conserver que la/les figure(s) réellement citée(s) ou liée(s) à la réponse du LLM
    aligned_figures = filter_figures_by_answer(final_answer, unique_figures)

    t_end = time.perf_counter()
    grounded = bool(unique_citations or aligned_figures or "list_accessible_documents" in tools_used)

    return AskResponse(
        question=question,
        answer=final_answer or NO_ACCESS_MSG,
        grounded=grounded,
        citations=unique_citations,
        figures=aligned_figures,
        tools_used=tools_used,
        user_id=user.user_id,
        user_role=user.role,
        latency_ms=LatencyInfo(
            retrieval_ms=round((t_ret_end - t0) * 1000, 1),
            generation_ms=round((t_end - t_ret_end) * 1000, 1),
            total_ms=round((t_end - t0) * 1000, 1),
        ),
    )