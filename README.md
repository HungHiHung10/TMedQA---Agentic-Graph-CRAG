<div align="center">
  <img src="logo/TMed-QA.png" alt="TMed-QA logo" width="180"/>

  <h1>TMed-QA: Medical AI Agentic Corrective RAG (CRAG) System</h1>

  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python"/>
    <img src="https://img.shields.io/badge/FastAPI-2.0-009688?style=flat&logo=fastapi&logoColor=white" alt="FastAPI"/>
    <img src="https://img.shields.io/badge/LangGraph-Agentic_CRAG-1C3C3C?style=flat&logo=langgraph&logoColor=white" alt="LangGraph"/>
    <img src="https://img.shields.io/badge/LangChain-RAG_Pipeline-1C3C3C?style=flat&logo=langchain&logoColor=white" alt="LangChain"/>
    <img src="https://img.shields.io/badge/PyTorch-Inference-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch"/>
    <img src="https://img.shields.io/badge/Hugging_Face-SBERT_%26_Reranker-FFD21E?style=flat&logo=huggingface&logoColor=black" alt="Hugging Face"/>
    <img src="https://img.shields.io/badge/Google_Gemini-LLM_Fallback-8E75B2?style=flat&logo=googlegemini&logoColor=white" alt="Google Gemini"/>
  </p>
</div>

**TMed-QA** is an **Agentic Corrective Retrieval-Augmented Generation (CRAG)** web application designed for Traditional Vietnamese Medicine (Y học Cổ truyền - YHCT). Built on **LangGraph**, **FastAPI**, and **Sentence-Transformers (`vietnamese-sbert`)**, the system self-evaluates retrieved evidence, dynamically rewrites queries or falls back to web search when local context is insufficient, and generates clinical answers strictly grounded in verified textbooks.

To try it locally, follow [Installation & Setup](#installation--setup), then run [the web app](#running-the-application).

---

## Table of Contents

- [TMed-QA: Medical AI Agentic Corrective RAG (CRAG) System](#tmed-qa-medical-ai-agentic-corrective-rag-crag-system)
  - [Table of Contents](#table-of-contents)
  - [Key Features](#key-features)
  - [System Architecture](#system-architecture)
  - [Project Structure](#project-structure)
  - [Installation \& Setup](#installation--setup)
    - [1. Get the code](#1-get-the-code)
    - [2. Install dependencies](#2-install-dependencies)
    - [3. Configuration (.env)](#3-configuration-env)
  - [Running the Application](#running-the-application)
    - [Web App](#web-app)
  - [API Reference](#api-reference)
    - [`POST /api/chat`](#post-apichat)
    - [`GET /api/sources`](#get-apisources)
    - [`POST /api/sources/upload`](#post-apisourcesupload)
    - [`POST /api/sources/rebuild`](#post-apisourcesrebuild)
  - [Empirical Evaluation Benchmark](#empirical-evaluation-benchmark)
    - [Live Benchmark Results](#live-benchmark-results)
  - [Colab Quickstart](#colab-quickstart)
  - [Troubleshooting \& Optimizations](#troubleshooting--optimizations)
  - [License \& Acknowledgements](#license--acknowledgements)

---

## Key Features

1. **Agentic Corrective RAG (CRAG) Pipeline (Plan → Retrieve → Rerank → Expand)**
   - **Unified Query Planner & Chit-Chat Routing**: Fast-path rules (`0ms`) bypass retrieval for casual greetings (`"chào bạn"`, `"cảm ơn"`), while complex multi-part/cross-book queries trigger a single `temperature=0` JSON LLM Planner that outputs `{intent, audience, sub_queries, book_filter}`.
   - **Prebuilt Hybrid Retrieval (`Data/embedding/`)**: Combines Sparse BM25 (`sparse_bm25.npz`), Dense semantic vectors (`keepitreal/vietnamese-sbert`), and IDF-weighted Exact-Phrase matching via Reciprocal Rank Fusion (`RRF k=60`) across **4,905 structure-aware chunks**, with parallel sub-query execution, `book_filter`, Pediatric boost, and Dosage-aware boost.
   - **Cross-Encoder Reranker + Stratified Top-K (`AITeamVN/Vietnamese_Reranker`)**: Batched Vietnamese cross-encoder scoring allocates balanced slots per sub-query (up to 6–8 blocks for multi-part queries) and falls back safely to RRF if unavailable.
   - **Asymmetric Neighbor Expansion `[-1, +2]` & Interval Merging**: Expands winning chunks within the same book (stopping at disease boundaries) and stitches overlapping passages to preserve complete herbal formulas, dosage tables, and contraindications.
   - **Two-Tier Conversational Memory (Redis + SQLite)**: Hot sliding-window session cache in Redis (`TTL = 24h`) backed by durable SQLite storage (`chat_sessions`, `chat_messages`, `query_telemetry`) with history-aware query contextualization.
   - **Pediatric Safety & Anti-Hallucination Policy**: Prioritizes *Nhi Khoa YHCT* for pediatric queries, strictly cites verified evidence (`[1]`, `[2]`), and abstains cleanly without junk sources when context is insufficient.

2. **Full-Featured Modern Clinical Web UI**
   - **Modern Single-Page Application**: Built with responsive vanilla CSS and modern JS (no bloated frontend dependencies).
   - **Minimalist Vector Design**: 100% clean SVG vector line icons (no emojis), subtle animations, and high contrast typography.
   - **Bottom-Docked Chat Composer**: Full-height viewport flex layout with centered hero greeting and quick suggestion chips.
   - **Live Evidence Inspector**: Slide-over panel displaying real-time citations, section hierarchies, character counts, and full chunk previews.
   - **Dual Themes**: Instant Light and Dark mode toggle.

3. **Dynamic Knowledge Base Management**
   - **Built-in YHCT Corpus**: **4,905 structure-aware chunks** extracted from 4 authoritative textbooks:
     - *Nội Khoa YHCT* - GS. Hoàng Bảo Châu
     - *Bệnh Ngũ Quan YHCT*
     - *Nhi Khoa YHCT*
     - *Nội Khoa Y học Cổ truyền Toàn thư*
   - **Live Document Ingestion (`.pdf`, `.docx`, `.txt`, `.md`)**: Upload custom medical documents directly via the web UI. PDFs use PyMuPDF text extraction first and automatically fall back to **OpenRouter Vision OCR** (`google/gemma-4-31b-it:free` → Gemini fallback) with SHA-256 disk caching for scanned pages.

---

## System Architecture

Hệ thống **TMed-QA** được tách rõ thành 2 luồng xử lý nằm ngang: **(1) Offline Data Pipeline** tạo chỉ mục lai (Dense + Sparse BM25) và **(2) Online Agentic CRAG Pipeline** truy xuất 2 tầng (`Retrieve → Rerank`) không dùng LLM Grader.

### 1. Offline Data & Indexing Pipeline

```mermaid
flowchart LR
    PDF["4 Giáo trình YHCT\n(Data/books/*.pdf)"]
    OCR["DeepSeek-OCR 3B\n(Data/ocr/*.docx)"]
    CHUNK["Structure Chunking\n<= 256 tokens | 4.905 chunks"]
    EMBED["Hybrid Encoding\nvietnamese-sbert (768d) + BM25"]
    STORE[("Data/embedding/\ndense.npy + sparse_bm25.npz")]

    PDF --> OCR --> CHUNK --> EMBED --> STORE

    classDef step fill:#f8fafd,stroke:#cbd5e1,stroke-width:1.5px,color:#0f172a;
    classDef db fill:#eff6ff,stroke:#3b82f6,stroke-width:1.5px,color:#1e40af,font-weight:bold;
    class PDF,OCR,CHUNK,EMBED step;
    class STORE db;
```

### 2. Online Agentic CRAG Pipeline (Runtime)

```mermaid
flowchart LR
    USER(["User Query\n+ session_id"])
    MEM[("2-Tier Memory\nRedis + SQLite")]
    PLAN["Contextualize & Plan\nFast-Path / LLM JSON"]
    CHAT["Chit-chat Reply\n(< 5ms, No RAG)"]
    STORE[("Data/embedding/\n+ user_sources/")]
    RET["Stage 1: Parallel RRF\nBM25 + Dense + Phrase\n(book_filter + dosage)"]
    RERANK["Stage 2: Rerank\nVietnamese_Reranker\nStratified Top-K"]
    EXP["Neighbor Expand\n[-1, +2] + Merge"]
    ROUTE{"Sufficient\nEvidence?"}
    WEB["rewrite_query\n+ DuckDuckGo Top-3"]
    GEN["generate_answer\nGroq → Gemini\n(Pediatric Safety)"]
    OUT["Web SPA & Inspector\n+ Save Memory"]

    USER --> PLAN
    MEM -.->|"Recent Window + Summary"| PLAN
    PLAN -->|"chitchat"| CHAT --> OUT
    PLAN -->|"medical (1..4 sub-queries)"| RET --> RERANK --> ROUTE
    STORE -.->|"Hybrid RRF (k=60)"| RET
    ROUTE -->|"Yes"| EXP --> GEN --> OUT
    ROUTE -->|"No"| WEB --> GEN
    OUT -.->|"Persist Turn + Telemetry"| MEM

    classDef startend fill:#1a73e8,stroke:#1557b0,stroke-width:2px,color:#fff,font-weight:bold;
    classDef process fill:#f8fafd,stroke:#cbd5e1,stroke-width:1.5px,color:#0f172a;
    classDef decision fill:#fef3c7,stroke:#f59e0b,stroke-width:2px,color:#854d0e,font-weight:bold;
    classDef corrective fill:#fee2e2,stroke:#ef4444,stroke-width:1.5px,color:#991b1b;
    classDef generator fill:#ecfdf5,stroke:#10b981,stroke-width:2px,color:#065f46,font-weight:bold;
    classDef database fill:#eff6ff,stroke:#3b82f6,stroke-width:1.5px,color:#1e40af;

    class USER startend;
    class PLAN,CHAT,RET,RERANK,EXP,OUT process;
    class STORE,MEM database;
    class ROUTE decision;
    class WEB corrective;
    class GEN generator;
```

| Tầng xử lý | Thành phần / Model | Cơ chế Fallback & An toàn |
| :--- | :--- | :--- |
| **Offline Indexing** | DeepSeek-OCR 3B → Structure Chunking (`<= 256` tokens) → `keepitreal/vietnamese-sbert` + BM25 | Upload `.pdf` tự trích text (`PyMuPDF`) hoặc OCR bằng OpenRouter Vision → Gemini + cache SHA-256 |
| **Memory (2-Tier)** | **Redis** (Hot window 4 lượt, TTL 24h) + **SQLite** (Cold `chat_sessions`, `chat_messages`, `query_telemetry`) | Tự chạy thuần SQLite khi Redis chưa bật; khôi phục phiên khi F5 |
| **Planner & Routing** | Fast-Path Rule (`0ms`) cho chit-chat/câu đơn + LLM JSON Planner (`temperature=0`) tách `2–4` sub-queries & `book_filter` | Fallback về regex nếu Planner LLM lỗi; chit-chat không chạy RAG |
| **Stage 1: Retrieval** | `ArtifactHybridRetriever` — Parallel BM25 + Dense + IDF Phrase RRF (`k = 60`) + Dosage & Pediatric boost | Tự chuyển BM25 thuần nếu lệch chiều vector; kế thừa tiêu đề bệnh cha |
| **Stage 2: Rerank & Expand** | Pluggable Reranker: **API (`Jina v3 → Cohere v3.5 → Voyage 2.5`)** hoặc Local `Vietnamese_Reranker` → **Neighbor Expansion `[-1, +2]` + Interval Merge** | Circuit Breaker 429 tự chuyển provider; đổi API ↔ Local bằng 1 biến `.env` |
| **Generation & UI** | LLM Chain (`Groq` → `Gemini`), quy tắc **Pediatric Safety**, disclaimer tiếng Việt chuẩn, ẩn nguồn rác khi abstain | `_fallback_answer` trích đoạn nguyên văn khi LLM API lỗi |

---

## Project Structure

```text
TMed-QA/
├── app.py                     # ASGI web entry point (FastAPI)
├── main.py                    # Terminal CLI runner
├── eval/
│   ├── evaluate.py            # Automated 2-Tier Evaluation Harness (Rules + 4-Axis LLM Judge + diff)
│   └── eval_dataset.json      # 13 clinical YHCT scenarios / 16 turns (single & multi-turn)
├── logo/                      # TMed-QA logo (PNG)
├── Data/                      # PDFs, OCR .docx, chunking & prebuilt embedding artifacts
├── user_sources/              # Dynamic uploaded user documents storage
├── static/                    # Modern Clinical Web SPA (index.html, style.css, app.js)
└── modules/
    ├── settings.py            # Global environment variables, model names, paths
    ├── models.py              # Embeddings & multi-provider LLM loader (Groq, Gemini)
    ├── memory/
    │   └── store.py           # 2-tier Conversational Memory (Redis hot cache + SQLite durable store)
    ├── observability/
    │   └── tracing.py         # Opt-in LangFuse & LangSmith tracing callbacks + trace flushing
    ├── ingestion/
    │   ├── loaders.py         # PDF, Word (.docx) & plain-text loaders
    │   ├── pdf_ocr.py         # Hybrid PyMuPDF + OpenRouter Vision / Gemini OCR with SHA-256 cache
    │   ├── splitters.py       # Hierarchical medical section chunkers
    │   └── sources.py         # Document inventory, soft-delete & upload tracking
    ├── retrieval/
    │   ├── artifact_store.py  # Hybrid BM25 + Dense + Phrase RRF, book_filter, [-1, +2] neighbor expansion
    │   ├── retriever.py       # In-memory fallback hybrid retriever
    │   └── vector_store.py    # Artifact / Chroma / in-memory store factory
    ├── rag/
    │   ├── api_reranker.py    # Multi-provider API Reranker (Jina v3 → Cohere v3.5 → Voyage 2.5) + 429 Circuit Breaker
    │   ├── chains.py          # Planner, Contextualizer, Pluggable API/Local Reranker, Rewriter & Generator
    │   ├── graph.py           # LangGraph CRAG workflow (plan → retrieve → rerank → expand → generate)
    │   └── service.py         # Application service layer for QA invocations
    └── ui/
        ├── web_server.py      # Production FastAPI endpoints (/api/chat, /api/sessions, /api/sources)
        └── formatting.py      # Vietnamese citation formatters & clean abstention wrappers
```

---

## Installation & Setup

### 1. Get the code

Install Python 3.10 or later and Git. If you already have the project, open a terminal in the folder containing `app.py` and skip the clone.

```bash
git clone https://github.com/HungHiHung10/TMedQA---Agentic-Graph-CRAG.git TMed-QA
cd TMed-QA
```

### 2. Install dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Configuration (.env)

Create `.env` next to `app.py` if it does not already exist. This quickstart uses Groq for answer generation and in-memory retrieval with hashing embeddings, so no local model download or GPU is needed. Replace both Groq placeholders with your API key and a model ID available to your account. Keep `.env` out of Git.

```ini
LLM_PROVIDER=groq
GROQ_API_KEY=replace_with_your_groq_api_key
GROQ_MODEL=replace_with_your_groq_model_id
EMBEDDING_BACKEND=hashing
VECTOR_STORE_BACKEND=memory
ENABLE_WEB_SEARCH=false
```

For Gemini instead, set `LLM_PROVIDER=gemini` and provide `GEMINI_API_KEY` and `GEMINI_MODEL`. You can open the UI without an API key, but the chat needs a configured provider. Restart the app after changing `.env`.

---

## Running the Application

### Web App

From the project folder, run the command for your platform:

```powershell
.\.venv\Scripts\python.exe app.py
```

On Linux / macOS, with the virtual environment activated:

```bash
python app.py
```
Leave the terminal running and open [http://127.0.0.1:7860](http://127.0.0.1:7860). To test the full pipeline, send a question about the indexed textbooks, such as **“Chứng tý là gì?”**

If port 7860 is already in use, set `PORT` in your terminal before starting the web app:

```powershell
$env:PORT = "7861"
.\.venv\Scripts\python.exe app.py
```

On Linux / macOS, run `PORT=7861 python app.py`. Then open [http://127.0.0.1:7861](http://127.0.0.1:7861).

---

## API Reference

### `POST /api/chat`
Submits a clinical inquiry to the Agentic CRAG workflow (with 2-tier Redis + SQLite session memory).
* **Request:**
  ```json
  {
    "message": "Liệt dương là gì và cách điều trị theo Y học cổ truyền?",
    "session_id": "optional-session-uuid",
    "history": []
  }
  ```
* **Response:**
  ```json
  {
    "session_id": "a1b2c3d4...",
    "standalone_query": "Liệt dương là gì và cách điều trị theo Y học cổ truyền?",
    "memory_backend": "redis+sqlite",
    "is_chitchat": false,
    "verified": true,
    "answer": "Theo Y học cổ truyền, liệt dương (Dương nuy)... [1]",
    "elapsed": 9.2,
    "sources": [
      {
        "id": 1,
        "type": "Local knowledge base",
        "source": "Nội Khoa YHCT - GS Hoàng Bảo Châu",
        "section": "LIỆT DƯƠNG > CHỨNG TRỊ",
        "score": 0.89,
        "preview": "Liệt dương do thấp nhiệt kinh can..."
      }
    ],
    "status": "Hoàn thành trong 9.2s | 4 minh chứng (Reranker)"
  }
  ```

### `GET /api/sessions` & `GET / DELETE /api/sessions/{session_id}`
Lists, restores, or clears durable conversation sessions across Redis + SQLite.

### `GET /api/sources`
Returns the inventory of active medical textbooks and uploaded documents.

### `POST /api/sources/upload`
Uploads `.pdf` (PyMuPDF text + OpenRouter Vision / Gemini OCR), `.docx`, `.txt`, or `.md` files and refreshes the hybrid store.

### `POST /api/sources/rebuild`
Reloads the prebuilt `Data/embedding` hybrid artifact and re-indexes uploaded sources.

---

## Empirical Evaluation Benchmark

TMed-QA implements an automated **2-Tier Evaluation Harness** (`eval/evaluate.py`) over **13 unseen clinical scenarios / 16 turns** (`eval/eval_dataset.json`) covering Internal Medicine, Pediatrics, ENT/Eye/Skin, Pediatric Safety, Anti-Sycophancy, Multi-Turn Memory, and Out-of-Scope Abstention:

- **Tier 1 (Deterministic Rules, 0ms):** checks chit-chat routing, abstention cleanliness (no junk sources / no duplicate disclaimers), book attribution, required clinical terms/dosages, forbidden adult-dose leakage, and latency thresholds.
- **Tier 2 (4-Axis LLM-as-a-Judge, 1–5):**
  1. **Context Recall**: Does retrieved context contain all required herbs, dosages, and clinical warnings?
  2. **Faithfulness**: Strict adherence to retrieved context (Zero Hallucination).
  3. **Relevance**: Does the answer directly address the clinical question and intent?
  4. **Correctness**: Medical accuracy against verified YHCT textbooks (penalizing false abstentions).

### Benchmark Progression (`v1` → `v2` → `v3`)

- **`v1` (Baseline):** Hybrid BM25 + Dense + Phrase RRF, Cross-Encoder Reranker, Unified Planner, Asymmetric Neighbor Expansion `[-1, +2]`, 2-tier Memory.
- **`v2`:** Universal Parent Disease-Heading Enrichment + Runtime Heading BM25 Boost, Structured `aspect`/`hint_book` Planner, Single-Batch Reranking (`max_length=384`), Unaccented Rerank Split-Brain Fix.
- **`v3` (Local CPU Reranker):** 429 Circuit Breaker + Cooldown Failover, `gia giảm` Formula Heading Guard, Continuation Chunk Headers, Partial Answer Rule, and Local-Corpus-Only Scope Guard.
- **`v4` (API Reranker):** Pluggable Multi-Provider API Reranker (`Jina v3 → Cohere v3.5 → Voyage 2.5`) with 429 Circuit Breaker & concurrent multi-sub-query scoring — cuts P50 latency **4.1×** (`13.0s → 3.2s`) and saves ~1.8 GB RAM (switchable back to `local` / future quantized models via `.env`).

| Metric | `v1` (Baseline) | `v2` | `v3` (Local CPU) | **`v4` (API Reranker)** |
| :--- | :---: | :---: | :---: | :---: |
| **Tier 1 Rule Pass Rate** | 9 / 16 (56.2%) | 13 / 16 (81.2%) | **15 / 16 (93.8%)** | 13 / 16 (81.2%)* |
| **Context Recall (1–5)** | 4.00 | 4.50 | **4.62** | 4.38 |
| **Faithfulness (1–5)** | 5.00 | 4.94 | **4.94** | 4.75 |
| **Answer Relevance (1–5)** | — | — | **4.88** | **4.81** |
| **Correctness (1–5)** | 3.81 | 4.38 | **4.62** | 4.38 |
| **Latency P50 / P95** | 21.5s / 45.0s | 17.2s / 26.8s | 13.0s / 26.9s | **3.2s / 4.8s (-85% vs v1)** |
| **Turns Meeting Latency SLA** | 1 / 16 | 1 / 16 | 1 / 16 | **16 / 16 (100%)** |

> *\*`v4` runs `jina-reranker-v3` via API (all 16 turns under 5s, zero local Cross-Encoder RAM); set `RERANKER_BACKEND=local` in `.env` anytime to switch back to local `AITeamVN/Vietnamese_Reranker` (or future ONNX INT8 / GPU).*

Run the evaluation suite locally:
```bash
# Full 13-scenario (16-turn) benchmark with 4-axis LLM-as-a-Judge
python eval/evaluate.py --tag v3

# Compare against an earlier baseline run and also export Excel (.xlsx)
python eval/evaluate.py --tag v3 --compare v2 --export-xlsx

# Fast Tier-1 deterministic check only (no Judge API calls)
python eval/evaluate.py --tag quick --only T01,T02,T06 --no-judge
```

---

## Observability & Tracing (LangFuse / LangSmith)

TMed-QA supports **opt-in end-to-end LangGraph tracing** (`modules/observability/tracing.py`) with zero overhead when unconfigured. Check active tracing status via `GET /api/system/info` (`tracing_backend`).

- **Option A — LangFuse (Open-Source, Cloud Free or Self-Hosted Docker):**
  ```env
  LANGFUSE_PUBLIC_KEY=pk-lf-...
  LANGFUSE_SECRET_KEY=sk-lf-...
  LANGFUSE_HOST=https://cloud.langfuse.com   # or http://localhost:3000 for self-hosted
  ```
- **Option B — LangSmith (Native LangGraph Tracing):**
  ```env
  LANGSMITH_TRACING=true
  LANGSMITH_API_KEY=lsv2_...
  LANGSMITH_PROJECT=TMed-QA
  ```

---

## Colab Quickstart

To run on cloud GPU/CPU instances, access our maintained notebooks:

<p align="left">
  <a href="https://colab.research.google.com/drive/1-Hh52dIAnHE3QWzUYlKtvuf7IR0zksHY?usp=sharing">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab Notebook"/>
  </a>
</p>

---

## Troubleshooting & Optimizations

* **Missing UI Updates in Browser**:
  Web browsers aggressively cache static assets. Use **`Ctrl + F5`** (Hard Reload) to immediately pull fresh layouts. The FastAPI server is configured with `Cache-Control: no-cache`.
* **Slow First Query on CPU**:
  The first query may build the document index. With `EMBEDDING_BACKEND=huggingface`, it may also download and load the embedding model. Use `EMBEDDING_BACKEND=hashing` for a quick local smoke test or to bypass Keras/Transformers compatibility errors in the embedding path.
* **Vector Store Persistence**:
  Set `VECTOR_STORE_BACKEND=chroma` in `.env` to reuse an index on disk. If you change embedding backends or models, rebuild the index before querying it.

---

## License & Acknowledgements

- **LangGraph & LangChain**: Robust state graph execution framework.
- **HuggingFace & Sentence-Transformers**: Pretrained Vietnamese semantic embeddings (`keepitreal/vietnamese-sbert`).
- **Groq & Google Gemini**: Ultra-low-latency and reasoning LLM providers.
- **Medical References**: Bộ Y tế & Giáo trình Y học Cổ truyền Việt Nam.\n
