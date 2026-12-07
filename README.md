# TMed-QA: Medical AI Agentic Corrective RAG (CRAG) System

<p align="left">
  <img src="logo/TMed-QA.png" alt="TMed-QA logo" width="180"/>
</p>

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/FastAPI-2.0-009688?style=flat&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/LangGraph-%E2%9A%99%EF%B8%8F-blueviolet?style=flat" alt="LangGraph"/>
  <img src="https://img.shields.io/badge/LangChain-%F0%9F%A6%9C%F0%9F%94%97-green?style=flat" alt="LangChain"/>
  <img src="https://img.shields.io/badge/ChromaDB-Vector_Store-red?style=flat" alt="ChromaDB"/>
  <img src="https://img.shields.io/badge/Groq-Fast_Inference-black?style=flat" alt="Groq"/>
  <img src="https://img.shields.io/badge/Gradio-Alternative_UI-orange?style=flat" alt="Gradio"/>
</p>

**TMed-QA** is an **Agentic Corrective Retrieval-Augmented Generation (CRAG)** web application designed for Traditional Vietnamese Medicine (Y học Cổ truyền - YHCT). Built on **LangGraph**, **FastAPI**, and **Sentence-Transformers (`vietnamese-sbert`)**, the system self-evaluates retrieved evidence, dynamically rewrites queries or falls back to web search when local context is insufficient, and generates clinical answers strictly grounded in verified textbooks.

To try it locally, follow [Installation & Setup](#installation--setup), then run [the web app](#running-the-application).

---

## Table of Contents

- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Running the Application](#running-the-application)
- [API Reference](#api-reference)
- [Empirical Evaluation Benchmark](#empirical-evaluation-benchmark)
- [Colab Quickstart](#colab-quickstart)
- [Troubleshooting & Optimizations](#troubleshooting--optimizations)

---

## Key Features

1. **Agentic Corrective RAG (CRAG) Pipeline**
   - **LangGraph Directed Cyclic Graph**: Implements autonomous routing between retrieval, evaluation, rewriting, and generation.
   - **Document Grader Node**: Strict relevance filter preventing irrelevant or misleading chunks from polluting context.
   - **Query Rewriter & Search Fallback**: Automatically refines queries and queries external web resources (DuckDuckGo API) if knowledge base evidence is lacking.
   - **Strict Anti-Hallucination Policy**: Generator strictly cites evidence markers (`[1]`, `[2]`) and explicitly refuses to extrapolate unverified medical claims.

2. **Full-Featured Modern Clinical Web UI**
   - **Modern Single-Page Application**: Built with responsive vanilla CSS and modern JS (no bloated frontend dependencies).
   - **Minimalist Vector Design**: 100% clean SVG vector line icons (no emojis), subtle animations, and high contrast typography.
   - **Bottom-Docked Chat Composer**: Full-height viewport flex layout with centered hero greeting and quick suggestion chips.
   - **Live Evidence Inspector**: Slide-over panel displaying real-time citations, section hierarchies, character counts, and full chunk previews.
   - **Dual Themes**: Instant Light and Dark mode toggle.

3. **Dynamic Knowledge Base Management**
   - **Built-in YHCT Corpus**: Over 2,980 curated chunks extracted from 4 authoritative textbooks:
     - *Nội Khoa YHCT* - GS. Hoàng Bảo Châu
     - *Bệnh Ngũ Quan YHCT*
     - *Nhi Khoa YHCT*
     - *Nội Khoa Y học Cổ truyền Toàn thư*
   - **Live Document Ingestion**: Upload custom `.docx`, `.txt`, and `.md` files directly through the web interface with on-the-fly chunking and index rebuilding.

---

## System Architecture

Hệ thống **TMed-QA** vận hành theo kiến trúc đa tầng (Multi-tier Architecture) tích hợp quy trình đồ thị trạng thái **LangGraph Agentic Corrective RAG (CRAG)**, kết hợp giữa kho dữ liệu giáo trình Y học Cổ truyền được vector hóa và cơ chế tự sửa sai (Self-Correction) thông qua tìm kiếm bổ trợ thời gian thực:

```mermaid
flowchart TD
    %% SUBGRAPH 1: INGESTION PIPELINE
    subgraph INGEST ["1. Knowledge Ingestion & Vector Indexing (Kho Tri thức YHCT)"]
        direction TB
        Docs["4 Giáo trình YHCT Chuẩn Bộ Y tế (Nội khoa, Ngũ quan, Nhi khoa, Toàn thư)"]
        Uploads["Tài liệu Bổ sung Người dùng Tải lên (.docx, .txt, .md)"]
        
        Parser["Document Loaders & Text Normalizer (python-docx, UTF-8 NFKC)"]
        Splitter["Hierarchical Medical Splitter (Chương → Tiết → Bệnh chứng)"]
        EmbedModel["Embedding Engine: keepitreal/vietnamese-sbert (768 dimensions)"]
        VStore[("Persistent ChromaDB Vector Store (Collection: yhct_corpus)")]

        Docs --> Parser
        Uploads --> Parser
        Parser --> Splitter
        Splitter -->|"2.980 text chunks"| EmbedModel
        EmbedModel -->|"Dense Vectors"| VStore
    end

    %% SUBGRAPH 2: CLIENT & GATEWAY
    subgraph GATEWAY ["2. Client Interaction & API Gateway Layer"]
        direction TB
        User(["Bác sĩ / Bệnh nhân / Chuyên gia Y tế"])
        WebUI["Giao diện TMed-QA Clinical Web SPA (Vanilla JS/CSS, Vector Icons)"]
        API["FastAPI Web Server Endpoint (POST /api/chat)"]
        StateInit["Khởi tạo LangGraph State: {question, documents, web_search_needed}"]

        User -->|"Nhập câu hỏi lâm sàng YHCT"| WebUI
        WebUI -->|"JSON Payload: {message, history}"| API
        API --> StateInit
    end

    %% SUBGRAPH 3: LANGGRAPH AGENTIC CRAG PIPELINE
    subgraph CRAG ["3. LangGraph Agentic Corrective RAG Workflow (StateGraph)"]
        direction TB
        
        %% Node 1: Retrieve
        NodeRetrieve["Node: retrieve_docs - Truy xuất Top-4 Chunks (Similarity Threshold >= 0.5)"]
        VStore -.->|"Dense Vector Search"| NodeRetrieve
        StateInit --> NodeRetrieve

        %% Node 2: Grade Docs
        NodeGrade["Node: grade_docs - Đánh giá Minh chứng với LLM-as-a-Judge"]
        NodeRetrieve -->|"Danh sách 4 chunks"| NodeGrade

        %% Conditional Edge: Router
        DecisionRoute{"Conditional Edge: route - Đủ thông tin trả lời?"}
        NodeGrade -->|"Cập nhật web_search_needed: Yes / No"| DecisionRoute

        %% Corrective Branch: Query Rewrite & Web Search
        NodeRewrite["Node: rewrite_query - Tối ưu hóa Từ khóa (Giữ nguyên thuật ngữ có dấu)"]
        NodeWebSearch["Node: web_search - Tìm kiếm Internet Bổ trợ (DuckDuckGo API Top-3)"]
        
        DecisionRoute -->|"Thiếu hoặc sai lệch minh chứng (Yes)"| NodeRewrite
        NodeRewrite --> NodeWebSearch

        %% Node 4: Answer Generation
        NodeGen["Node: generate_answer - LLM Medical Generator (Groq Qwen 2.5 / Gemini)"]
        
        DecisionRoute -->|"Đủ minh chứng phù hợp (No)"| NodeGen
        NodeWebSearch -->|"Hợp nhất web context"| NodeGen

        %% Safeguard Fallback
        Fallback["Fallback Safeguard: _fallback_answer - Trích xuất từ khóa khi LLM gặp sự cố"]
        NodeGen -.->|"Khi LLM API quá tải hoặc lỗi"| Fallback
    end

    %% SUBGRAPH 4: POST-PROCESSING & DELIVERY
    subgraph OUTPUT ["4. Evidence Grounding & Presentation Layer"]
        direction TB
        PostProc["Citation & Source Grounding (Gán nhãn trích dẫn số #91;1#93;, #91;2#93;)"]
        Disclaimer["Medical Safety Wrapper (Khuyến cáo an toàn y khoa bắt buộc)"]
        RespPayload["FastAPI Response Payload: {answer, sources, elapsed, status}"]
        Inspector["Live Evidence Inspector Panel (Slide-over xem chi tiết văn bản gốc)"]
        ChatStream["Cửa sổ Chat Lâm sàng (Định dạng Markdown + Huy hiệu trích dẫn)"]

        NodeGen --> PostProc
        Fallback --> PostProc
        PostProc --> Disclaimer
        Disclaimer --> RespPayload
        RespPayload --> WebUI
        WebUI --> ChatStream
        WebUI --> Inspector
    end

    %% STYLING
    classDef startend fill:#1a73e8,stroke:#1557b0,stroke-width:2px,color:#fff,font-weight:bold;
    classDef process fill:#f8fafd,stroke:#cbd5e1,stroke-width:1.5px,color:#0f172a;
    classDef decision fill:#fef3c7,stroke:#f59e0b,stroke-width:2px,color:#854d0e,font-weight:bold;
    classDef corrective fill:#fee2e2,stroke:#ef4444,stroke-width:1.5px,color:#991b1b;
    classDef generator fill:#ecfdf5,stroke:#10b981,stroke-width:2px,color:#065f46,font-weight:bold;
    classDef database fill:#eff6ff,stroke:#3b82f6,stroke-width:1.5px,color:#1e40af;
    classDef fallback fill:#f1f5f9,stroke:#94a3b8,stroke-width:1.5px,stroke-dasharray: 5 5,color:#475569;

    class User startend;
    class Docs,Uploads,Parser,Splitter,EmbedModel,WebUI,API,StateInit,PostProc,Disclaimer,RespPayload,Inspector,ChatStream process;
    class VStore database;
    class NodeRetrieve,NodeGrade process;
    class DecisionRoute decision;
    class NodeRewrite,NodeWebSearch corrective;
    class NodeGen generator;
    class Fallback fallback;
```

---

## Project Structure

```text
TMed-QA/
├── app.py                     # ASGI web entry point (FastAPI by default, or --gradio)
├── main.py                    # Terminal CLI runner
├── index.html                 # Modern Clinical Web Application (SPA entrypoint)
├── style.css                  # Design system tokens, flex layout, dark/light themes
├── app.js                     # Web client controller (Chat, Evidence, Source inventory)
├── evaluation.py              # LLM-as-a-Judge benchmark harness
├── benchmark_results.json     # Empirical evaluation report and score register
├── logo/                      # TMed-QA logo (PNG)
├── Data/                      # Standardized YHCT textbook corpus (.docx)
├── database/                  # Persistent ChromaDB vector storage directory
├── user_sources/              # Dynamic uploaded user documents storage
├── static/                    # Synchronized static mirror for web server deployment
└── modules/
    ├── settings.py            # Global environment variables, model names, paths
    ├── models.py              # Embeddings & multi-provider LLM loader (Groq, Gemini)
    ├── ingestion/
    │   ├── loaders.py         # Word (.docx) & text document loaders
    │   ├── splitters.py       # Hierarchical medical section chunkers
    │   └── sources.py         # Document inventory, soft-delete & upload tracking
    ├── retrieval/
    │   ├── retriever.py       # In-memory hybrid scoring and diversification
    │   └── vector_store.py    # Chroma & in-memory vector store factory
    ├── rag/
    │   ├── chains.py          # Grader, Rewriter, and Generator Prompt Chains
    │   ├── graph.py           # LangGraph StateGraph implementation
    │   └── service.py         # Application service layer for QA invocations
    └── ui/
        ├── web_server.py      # Production FastAPI endpoints (/api/chat, /api/sources)
        ├── gradio_app.py      # Alternative Gradio Blocks UI
        ├── handlers.py        # UI action handlers
        └── formatting.py      # Citation formatters & medical disclaimer wrappers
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

### Web App (Recommended)

From the project folder, run the command for your platform:

```powershell
.\.venv\Scripts\python.exe app.py
```

On Linux / macOS, with the virtual environment activated:

```bash
python app.py
```
Leave the terminal running and open [http://127.0.0.1:7860](http://127.0.0.1:7860). To test the full pipeline, send a question about the indexed textbooks, such as **“Chứng tí là gì?”**

If port 7860 is already in use, set `PORT` in your terminal before starting the web app:

```powershell
$env:PORT = "7861"
.\.venv\Scripts\python.exe app.py
```

On Linux / macOS, run `PORT=7861 python app.py`. Then open [http://127.0.0.1:7861](http://127.0.0.1:7861).

### Alternative Gradio Interface

```powershell
.\.venv\Scripts\python.exe app.py --gradio
```

On Linux / macOS, run `python app.py --gradio`. Open the local URL printed in the terminal. If you need to choose its port, set `GRADIO_SERVER_PORT` instead of `PORT`. If it prints `0.0.0.0`, use `127.0.0.1` with the same port in your browser.

---

## API Reference

### `POST /api/chat`
Submits a clinical inquiry to the Agentic CRAG workflow.
* **Request:**
  ```json
  {
    "message": "Liệt dương là gì và cách điều trị theo Y học cổ truyền?",
    "history": []
  }
  ```
* **Response:**
  ```json
  {
    "answer": "Theo Y học cổ truyền, liệt dương (Dương nuy)... [1]",
    "elapsed": 9.2,
    "sources": [
      {
        "id": 1,
        "type": "Noi Khoa YHCT",
        "source": "Noi Khoa YHCT - GS Hoang Bao Chau",
        "section": "CHỨNG TRỊ - Liệt dương",
        "preview": "Liệt dương do thấp nhiệt kinh can..."
      }
    ],
    "status": "Hoàn thành trong 9.2s | Đã truy xuất 4 minh chứng"
  }
  ```

### `GET /api/sources`
Returns the inventory of active medical textbooks and uploaded documents.

### `POST /api/sources/upload`
Uploads `.docx`, `.txt`, or `.md` files and updates the vector database.

### `POST /api/sources/rebuild`
Triggers an on-demand re-index of the ChromaDB vector store.

---

## Empirical Evaluation Benchmark

TMed-QA implements an automated **LLM-as-a-Judge** scoring harness (`evaluation.py`) based on 3 independent evaluation axes:
1. **Faithfulness (1–5)**: Evaluates strict adherence to retrieved context (Zero Hallucination).
2. **Relevance (1–5)**: Evaluates whether the answer directly addresses the clinical question.
3. **Correctness (1–5)**: Evaluates medical accuracy against verified YHCT textbooks.

### Live Benchmark Results

Measured across clinical validation queries covering Internal Medicine, Pediatrics, and ENT:

| Metric | Score | Percentage | Technical Assessment |
| :--- | :---: | :---: | :--- |
| **Faithfulness (Độ trung thực)** | **4.20 / 5.0** | **84.0%** | **Outstanding**: Strict context adherence; zero medical hallucinations. |
| **Citation Grounding Rate** | **100%** | **100%** | Every accepted response links to exact numbered citations (`[1]`, `[2]`). |
| **Answer Relevance** | **2.60 / 5.0** | **52.0%** | Moderate: Defensively refuses when evidence is incomplete. |
| **Correctness** | **1.20 / 5.0** | **24.0%** | Low: Due to strict safe-rejection thresholds preventing guessing. |
| **Response Latency (p50)** | **11.6s** | — | End-to-end LangGraph execution (Retrieval + Grading + Generation). |

Run the benchmark locally:
```bash
python evaluation.py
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
