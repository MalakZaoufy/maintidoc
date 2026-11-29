import httpx
import streamlit as st

from maintidoc.config import settings

st.set_page_config(page_title="MAINTiDOC — Étape 1", page_icon="📘", layout="wide")
API_URL = settings.api_base_url

st.title("📘 MAINTiDOC — Assistant Documentaire RAG (Étape 1 + CLIP)")
st.caption("RAG multimodal avec PyMuPDF + OCR, BGE-M3, CLIP, Qdrant, LangChain, Ollama/Qwen et contrôle d'accès RBAC.")

# --- Barre latérale : santé + profil utilisateur ---
with st.sidebar:
    st.header("🔐 Profil utilisateur (Démo RBAC)")
    try:
        users = httpx.get(f"{API_URL}/api/v1/users", timeout=5.0).json()
    except Exception as exc:
        st.error(f"Impossible de joindre l'API FastAPI ({API_URL}) : {exc}")
        st.stop()

    user_map = {f"{u['display_name']} ({u['user_id']})": u for u in users}
    selected_label = st.selectbox("Connecté en tant que :", list(user_map.keys()))
    current_user = user_map[selected_label]
    st.info(f"**Rôle** : `{current_user['role']}`\n\n{current_user['description']}")

    # Réinitialiser l'historique si on change de profil
    if st.session_state.get("active_user_id") != current_user["user_id"]:
        st.session_state["active_user_id"] = current_user["user_id"]
        st.session_state["messages"] = []

    st.divider()
    top_k = st.slider("Nombre de passages (top-k)", min_value=1, max_value=8, value=5)
    use_agent = st.toggle("🤖 Mode Agentique (LangChain Tools)", value=True)
    st.divider()
    st.header("🩺 État du système")
    try:
        health = httpx.get(f"{API_URL}/health", timeout=15.0).json()
        st.write(
            f"- Qdrant : {'🟢 OK' if health['qdrant_ok'] else '🔴 KO'} "
            f"({health['indexed_chunks']} chunks | {health.get('indexed_figures', 0)} figures CLIP)"
        )
        st.write(f"- Ollama : {'🟢 OK' if health['ollama_ok'] else '🔴 KO'} (`{health['llm_model']}`)")
    except Exception:
        st.warning("⏳ Vérification `/health` lente ou en attente (API occupée).")

# --- Onglets ---
tab_chat, tab_docs = st.tabs(["💬 Questions / Réponses", "📂 Documents accessibles"])

with tab_docs:
    st.subheader(f"Documents autorisés pour `{current_user['user_id']}` (`{current_user['role']}`)")
    docs_resp = httpx.get(
        f"{API_URL}/api/v1/documents",
        headers={"X-User-Id": current_user["user_id"]},
        timeout=5.0,
    )
    docs = docs_resp.json()
    if docs:
        st.dataframe(docs, use_container_width=True)
    else:
        st.warning("Aucun document autorisé pour ce profil.")

with tab_chat:
    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tools_used"):
                st.caption(f"🤖 Outils appelés par l'agent : `{', '.join(msg['tools_used'])}`")
            if msg.get("figures"):
                with st.expander(f"🖼️ Figures pertinentes retrouvées via CLIP ({len(msg['figures'])})"):
                    for fig in msg["figures"]:
                        st.image(
                            fig["image_path"],
                            caption=f"Page {fig['page']} — {fig['caption']} (score CLIP : {fig['score']})",
                            use_container_width=True,
                        )
            if msg.get("citations"):
                with st.expander(f"🔎 Références vérifiables ({len(msg['citations'])} passages)"):
                    for idx, c in enumerate(msg["citations"], start=1):
                        st.markdown(
                            f"**[{idx}] {c['title']}** — `v{c['version']}` | **Page {c['page']}** "
                            f"| Score : `{c['score']}` | Extraction : `{c['extraction_method']}`"
                        )
                        st.code(c["excerpt"], language="text")

    if question := st.chat_input("Posez votre question technique sur le document..."):
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Recherche dans Qdrant (BGE-M3 + CLIP) et génération de la réponse..."):
                resp = httpx.post(
                    f"{API_URL}/api/v1/ask",
                    headers={"X-User-Id": current_user["user_id"]},
                    json={"question": question, "top_k": top_k, "use_agent": use_agent},
                    timeout=240.0,
                )
                data = resp.json()

            if data["grounded"]:
                st.success("Réponse sourcée à partir de passages autorisés")
            else:
                st.warning("Aucun passage accessible ou pertinent trouvé")

            st.markdown(data["answer"])
            lat = data["latency_ms"]
            st.caption(
                f"⏱️ Retrieval : {lat['retrieval_ms']} ms | "
                f"Génération : {lat['generation_ms']} ms | Total : {lat['total_ms']} ms"
            )
            if data.get("tools_used"):
                st.caption(f"🤖 Outils appelés par l'agent : `{', '.join(data['tools_used'])}`")

            if data.get("figures"):
                with st.expander(f"🖼️ Figures pertinentes retrouvées via CLIP ({len(data['figures'])})", expanded=True):
                    for fig in data["figures"]:
                        st.image(
                            fig["image_path"],
                            caption=f"Page {fig['page']} — {fig['caption']} (score CLIP : {fig['score']})",
                            use_container_width=True,
                        )

            if data["citations"]:
                with st.expander(f"🔎 Références vérifiables ({len(data['citations'])} passages)"):
                    for idx, c in enumerate(data["citations"], start=1):
                        st.markdown(
                            f"**[{idx}] {c['title']}** — `v{c['version']}` | **Page {c['page']}** "
                            f"| Score : `{c['score']}` | Extraction : `{c['extraction_method']}`"
                        )
                        st.code(c["excerpt"], language="text")

            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": data["answer"],
                    "citations": data["citations"],
                    "figures": data.get("figures", []),
                    "tools_used": data.get("tools_used", []),
                }
            )