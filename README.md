# 📘 MAINTiDOC — Étape 1 : Socle Documentaire, RAG Multimodal & Agentique

**MAINTiDOC** est un assistant IA local de questions-réponses techniques sur documents PDF, conçu selon une architecture incrémentale en 4 étapes.  
Ce dépôt implémente l'**Étape 1** (socle documentaire, RAG multimodal texte/tableaux/figures et orchestration agentique LangChain) avec contrôle d'accès **RBAC** côté serveur et citations vérifiables.

---

## ✨ Fonctionnalités réalisées (Étape 1)

* **Ingestion multimodale locale (`PyMuPDF` + `RapidOCR`)** :
  * Extraction du texte page par page avec conservation exacte des numéros de pages.
  * Fallback **OCR local** (`RapidOCR` / ONNX Runtime) déclenché automatiquement sur les pages scannées.
  * Extraction des **tableaux en Markdown** (`pymupdf_table`).
  * Découpage en passages (*chunking* `1000` caractères, *overlap* `180`) avec identifiants déterministes (`uuid5`) garantissant une ré-indexation **idempotente** (zéro doublon).
* **Indexation vectorielle & Figures CLIP (`Qdrant`)** :
  * Collection texte & tableaux **`maintidoc_text_v1`** avec embeddings multilingues **`BAAI/bge-m3`** (`1024` dimensions).
  * Collection figures **`maintidoc_images_v1`** avec **`clip-ViT-B-32`** (`512` dimensions) et recherche texte (FR/EN) → images via **`clip-ViT-B-32-multilingual-v1`**.
  * Alignement automatique réponse ↔ figure (`filter_figures_by_answer`) pour n'afficher que la ou les figures réellement citées par la réponse.
* **RAG Classique & RAG Agentique (`LangChain` + `Ollama / Qwen 2.5`)** :
  * Chaîne RAG linéaire (`rag.py`) et **mode agentique par sélection d'outils** (`agent_rag.py` via `bind_tools` : `search_document_text`, `search_document_figures`, `list_accessible_documents`).
  * Prompts versionnés (`prompts/v1/rag_system.txt`) anti-hallucination avec format de citation strict `[Titre | vVersion | p.X]`.
* **Contrôle d'accès RBAC côté serveur** :
  * Identification via header HTTP `X-User-Id` résolu dans `config/users.json` (`technician`, `supervisor`, `guest`).
  * Filtrage obligatoire appliqué directement dans **Qdrant** (`allowed_roles`, `status == "active"`), avec court-circuit sans appel LLM si aucun passage n'est autorisé.
* **Architecture découplée (`FastAPI` + `Streamlit`) & Tests (`pytest`)** :
  * API REST documentée via Swagger (`/docs`), interface Streamlit connectée exclusivement à l'API, et suite de tests automatisés (`6/6 PASSED`).

---

## 🏗️ Architecture & Structure du dépôt

```text
maintidoc/
├── pyproject.toml                 # Dépendances et package Python (src-layout)
├── docker-compose.yml             # Déploiement local de Qdrant (port 6333)
├── .env.example                   # Modèle de variables d'environnement
├── config/
│   └── users.json                 # Profils et rôles RBAC côté serveur
├── data/
│   ├── manifest.csv               # Métadonnées maîtres (versions, statuts, droits d'accès)
│   ├── raw/                       # Documents PDF sources
│   └── processed/                 # Chunks JSONL, rapport d'ingestion et figures PNG (générés)
├── prompts/
│   └── v1/rag_system.txt          # Prompt système versionné
├── docs/                          # Rapports et livrables documentaires (L1.1, L1.6)
├── src/maintidoc/
│   ├── config.py                  # Configuration Pydantic Settings (.env)
│   ├── schemas.py                 # Contrats de données Pydantic v2
│   ├── rbac.py                    # Gestion des droits et filtres Qdrant
│   ├── ingestion.py               # Extraction PyMuPDF + RapidOCR + tableaux + chunking
│   ├── images_clip.py             # Extraction figures PNG + CLIP + alignement réponse/figure
│   ├── vectorstore.py             # Embeddings BGE-M3 + indexation Qdrant
│   ├── rag.py                     # Chaîne RAG linéaire (LangChain LCEL)
│   ├── agent_rag.py               # RAG agentique (LangChain Tool Calling)
│   ├── api.py                     # Backend REST FastAPI
│   └── ui.py                      # Interface web Streamlit
└── tests/
    └── test_maintidoc.py          # Tests unitaires et d'intégration RBAC (pytest)
```

---

## ⚙️ Prérequis

* **Python 3.10+** (testé sous Python 3.13 / Windows PowerShell)
* **Docker Desktop** (pour Qdrant) — *ou mode local sur disque via `QDRANT_MODE=local`*
* **Ollama** avec le modèle `qwen2.5:3b` :
  ```powershell
  ollama pull qwen2.5:3b
  ```

---

## 🚀 Installation et exécution (Windows PowerShell)

### 1. Cloner le dépôt et installer l'environnement

```powershell
git clone https://github.com/MalakZaoufy/maintidoc.git
cd maintidoc

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e .
```

### 2. Configurer `.env` et démarrer Qdrant

```powershell
Copy-Item .env.example .env
# Vérifier dans .env : LLM_MODEL=qwen2.5:3b et API_BASE_URL=http://localhost:8001

docker compose up -d
```
Dashboard Qdrant disponible sur : `http://localhost:6333/dashboard`

### 3. Exécuter le pipeline d'ingestion et d'indexation

Placez le PDF source dans `data\raw\attention_is_all_you_need.pdf` (déclaré dans `data\manifest.csv`), puis lancez :

```powershell
# 1. Extraction texte + OCR + tableaux Markdown -> data/processed/chunks.jsonl
python -m maintidoc.ingestion

# 2. Extraction des figures PNG + indexation CLIP -> Qdrant (maintidoc_images_v1)
python -m maintidoc.images_clip

# 3. Embeddings BGE-M3 + indexation texte/tableaux -> Qdrant (maintidoc_text_v1)
python -m maintidoc.vectorstore
```

### 4. Lancer l'API FastAPI et l'interface Streamlit

Ouvrez **deux terminaux PowerShell** (avec `.venv` activé) :

```powershell
# Terminal 1 — Backend FastAPI (Swagger sur http://localhost:8001/docs)
uvicorn maintidoc.api:app --reload --port 8001
```

```powershell
# Terminal 2 — Interface Streamlit (http://localhost:8501)
streamlit run src\maintidoc\ui.py
```

---

## 🔐 Profils de démonstration RBAC & Endpoints API

| `X-User-Id` | Rôle | Accès à `DOC-001` | Comportement attendu |
| :--- | :--- | :---: | :--- |
| `tech_01` | `technician` | ✅ Autorisé | Réponse sourcée + citations + figures ciblées |
| `sup_01` | `supervisor` | ✅ Autorisé | Accès complet (documents internes et restreints) |
| `guest_01` | `guest` | ❌ Bloqué | `grounded: false`, `0` citation, `0` figure, `generation_ms: 0` |

**Routes principales FastAPI** :
* `GET /health` — état de l'API, nombre de chunks et figures dans Qdrant, statut Ollama.
* `GET /api/v1/users` — profils de démonstration disponibles.
* `GET /api/v1/documents` — liste des documents accessibles selon `X-User-Id`.
* `POST /api/v1/ask` — Q&A RAG classique ou agentique (`use_agent: true/false`).

---

## 🧪 Tests automatisés

```powershell
pytest -v
```

Tests couverts (**`6 passed`**) :
* Nettoyage textuel et suppression des césures (`clean_text`).
* Extraction complète des 11 pages et des tableaux Markdown (`extract_pdf_pages`).
* Construction stricte des filtres RBAC Qdrant (`build_qdrant_filter`).
* Rejet `401 Unauthorized` en l'absence d'en-tête `X-User-Id`.
* Blocage complet du profil `guest_01` (`0` passage, `0` figure).
* Réponse sourcée avec citations de pages vérifiables pour `tech_01`.

---

## 🗺️ Feuille de route (Étapes suivantes)

* **Étape 2** : Extension à 30–50 documents (2 familles d'équipements), analyse de photos via VLM (`Qwen2.5-VL`), fine-tuning d'un reranker multilingue (`nDCG@5` / `MRR@10`) et sorties Pydantic avec clarifications.
* **Étape 3** : Orchestration **LangGraph**, serveur/client **MCP** maintenance et création de tickets avec validation **Human-in-the-Loop** (`approval_token` + idempotence).
* **Étape 4** : Bot Telegram/Discord relié à FastAPI, Docker Compose complet, tests sécurité (prompt injection) et évaluation sur ~150 scénarios.
## Captures 
![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)
![alt text](image-3.png)
![alt text](image-4.png)