import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from modules.ingestion.sources import (
    SUPPORTED_USER_SOURCE_EXTS,
    delete_uploaded_file,
    deleted_sources,
    list_sources,
    restore_source,
    safe_filename,
    uploaded_names,
)
from modules.memory.store import get_memory_store
from modules.observability.tracing import get_tracing_status
from modules.rag.chains import get_reranker_info
from modules.rag.service import (
    answer_question as run_question,
    clear_retriever,
    get_store_info,
    rebuild_store,
)
from modules.settings import (
    BASE_DIR,
    EMBEDDING_MODEL_NAME,
    LLM_API_PROVIDERS,
    LLM_MODEL,
    LLM_PROVIDER,
    RERANK_CANDIDATE_K,
    RERANKER_MODEL_NAME,
    RERANKER_SCORE_THRESHOLD,
    RETRIEVAL_K,
    USER_SOURCES_DIR,
)
from modules.ui.formatting import (
    finalize_answer,
    is_pure_abstention,
    preview,
    section_label,
    source_label,
    source_type,
)

STATIC_DIR = BASE_DIR / "static"
LOGO_PATH = BASE_DIR / "logo" / "TMed-QA.png"

app = FastAPI(title="TMed-QA API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    history: Optional[List[Dict[str, str]]] = None


class DeleteSourceRequest(BaseModel):
    filename: str


@app.get("/logo/TMed-QA.png")
async def get_brand_logo():
    if LOGO_PATH.exists():
        return FileResponse(LOGO_PATH, media_type="image/png")
    raise HTTPException(status_code=404, detail="Logo not found")


@app.get("/api/system/info")
async def get_system_info():
    store_info = get_store_info()
    provider_cfg = LLM_API_PROVIDERS.get(LLM_PROVIDER, {})
    active_llm_model = os.getenv(provider_cfg.get("model_env", ""), "").strip() or LLM_MODEL or "Auto"
    return {
        "title": "TMed-QA",
        "description": "Agentic Corrective RAG (CRAG) Medical Assistant (Hybrid RRF + Cross-Encoder Reranker)",
        "embedding_model": EMBEDDING_MODEL_NAME,
        "reranker_model": get_reranker_info(),
        "reranker_threshold": float(os.getenv("RERANKER_SCORE_THRESHOLD", str(RERANKER_SCORE_THRESHOLD))),
        "rerank_candidate_k": int(os.getenv("RERANK_CANDIDATE_K", str(RERANK_CANDIDATE_K))),
        "llm_provider": LLM_PROVIDER,
        "llm_model": active_llm_model,
        "retrieval_k": int(os.getenv("RETRIEVAL_K", str(RETRIEVAL_K))),
        "vector_store_backend": store_info["vector_store_backend"],
        "embedding_run_id": store_info["embedding_run_id"],
        "chunk_count": store_info["chunk_count"],
        "memory_backend": get_memory_store().backend_summary,
        "tracing_backend": get_tracing_status()["summary"],
        "status": "online",
    }


@app.get("/api/sessions")
async def api_list_sessions(limit: int = 20):
    return {"sessions": get_memory_store().list_sessions(limit=limit)}


@app.get("/api/sessions/{session_id}")
async def api_get_session(session_id: str):
    messages = get_memory_store().get_session_history(session_id)
    return {"session_id": session_id, "messages": messages}


@app.delete("/api/sessions/{session_id}")
async def api_delete_session(session_id: str):
    get_memory_store().clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.post("/api/chat")
async def api_chat(req: ChatRequest):
    question = (req.message or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Vui lòng nhập câu hỏi.")

    session_id = (req.session_id or "").strip() or uuid.uuid4().hex
    memory = get_memory_store()

    try:
        result, elapsed = run_question(question, session_id=session_id, history=req.history)
        is_chitchat = bool(result.get("is_chitchat", False))
        raw_generation = result.get("generation", "")
        documents = [] if is_chitchat else (result.get("documents", []) or [])
        reranker_used = bool(result.get("reranker_used", False))
        standalone_query = result.get("standalone_question") or question
        web_search_used = result.get("web_search_needed") == "Yes"

        if is_chitchat:
            final_answer = raw_generation.strip()
            formatted_docs = []
            top_rerank_score = None
            verified = False
            status_text = f"Hoàn thành trong {elapsed:.2f}s | Giao tiếp thông thường"
        else:
            abstained = is_pure_abstention(raw_generation)
            if abstained:
                documents = []
            final_answer = finalize_answer(question, raw_generation, documents)

            formatted_docs = []
            top_rerank_score = None
            for index, doc in enumerate(documents, start=1):
                metadata = getattr(doc, "metadata", {}) or {}
                content = getattr(doc, "page_content", str(doc)) or ""
                r_score = metadata.get("rerank_score")
                if index == 1 and r_score is not None:
                    top_rerank_score = float(r_score)
                score = r_score if r_score is not None else metadata.get("rrf_score")
                formatted_docs.append({
                    "id": index,
                    "type": source_type(metadata),
                    "source": source_label(metadata),
                    "section": section_label(metadata),
                    "preview": preview(content, limit=280),
                    "content": content,
                    "chars": len(content),
                    "score": score,
                    "rerank_score": r_score,
                    "rrf_score": metadata.get("rrf_score"),
                })
            verified = bool(formatted_docs) and not abstained
            mode_label = "Reranker" if reranker_used else "RRF Fallback"
            status_text = f"Hoàn thành trong {elapsed:.1f}s | {len(formatted_docs)} minh chứng ({mode_label})"

        memory.save_turn(
            session_id=session_id,
            user_message=question,
            assistant_message=final_answer,
            standalone_query=standalone_query,
            sources=formatted_docs,
            top_rerank_score=top_rerank_score,
            reranker_used=reranker_used,
            web_search_used=web_search_used,
            elapsed_sec=elapsed,
        )

        return {
            "session_id": session_id,
            "standalone_query": standalone_query,
            "memory_backend": memory.backend_summary,
            "is_chitchat": is_chitchat,
            "verified": verified,
            "answer": final_answer,
            "raw_generation": raw_generation,
            "elapsed": round(elapsed, 2),
            "reranker_used": reranker_used,
            "sources": formatted_docs,
            "status": status_text,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý câu hỏi: {exc}")


@app.get("/api/sources")
async def api_get_sources():
    try:
        sources_list = list_sources()
        uploaded_files = uploaded_names()
        return {
            "sources": sources_list,
            "uploaded": uploaded_files,
            "count": len(sources_list),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi lấy danh sách nguồn: {exc}")


@app.post("/api/sources/upload")
async def api_upload_sources(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Không có tệp nào được chọn.")

    USER_SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    skipped = []

    for file in files:
        filename = file.filename or ""
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_USER_SOURCE_EXTS:
            skipped.append(filename)
            continue

        clean_name = safe_filename(filename)
        target = USER_SOURCES_DIR / clean_name
        counter = 1
        while target.exists() and target.name not in deleted_sources():
            target = USER_SOURCES_DIR / f"{target.stem}_{counter}{target.suffix}"
            counter += 1

        with open(target, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        restore_source(target.name)
        saved.append(target.name)

    clear_retriever()

    message_parts = []
    if saved:
        message_parts.append(f"Đã tải lên {len(saved)} tệp: {', '.join(saved)}.")
        message_parts.append("Bộ nhớ đệm retriever đã được xóa sạch. Hệ thống sẵn sàng tra cứu với dữ liệu mới.")
    if skipped:
        message_parts.append(f"Bỏ qua tệp không hỗ trợ: {', '.join(skipped)}.")

    return {
        "saved": saved,
        "skipped": skipped,
        "message": " ".join(message_parts) if message_parts else "Không có tệp hợp lệ nào được tải lên.",
        "sources": list_sources(),
        "uploaded": uploaded_names(),
    }


@app.post("/api/sources/delete")
async def api_delete_source(req: DeleteSourceRequest):
    filename = (req.filename or "").strip()
    if not filename:
        raise HTTPException(status_code=400, detail="Tên tệp không được để trống.")

    deleted, status_msg = delete_uploaded_file(filename)
    if deleted:
        clear_retriever()
    return {
        "status": status_msg,
        "sources": list_sources(),
        "uploaded": uploaded_names(),
    }


@app.post("/api/sources/rebuild")
async def api_rebuild_store():
    try:
        msg = rebuild_store()
        return {
            "status": "success",
            "message": msg,
            "sources": list_sources(),
            "uploaded": uploaded_names(),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Tái lập thất bại: {exc}")


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/style.css")
async def get_style_css():
    headers = {"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    css_file = STATIC_DIR / "style.css"
    if css_file.exists():
        return FileResponse(css_file, media_type="text/css", headers=headers)
    raise HTTPException(status_code=404, detail="style.css not found")


@app.get("/app.js")
async def get_app_js():
    headers = {"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    js_file = STATIC_DIR / "app.js"
    if js_file.exists():
        return FileResponse(js_file, media_type="application/javascript", headers=headers)
    raise HTTPException(status_code=404, detail="app.js not found")


@app.get("/favicon.ico")
async def get_favicon():
    if LOGO_PATH.exists():
        return FileResponse(LOGO_PATH, media_type="image/png")
    raise HTTPException(status_code=404, detail="favicon not found")


@app.get("/")
async def root_index():
    headers = {"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    static_index = STATIC_DIR / "index.html"
    if static_index.exists():
        return FileResponse(static_index, headers=headers)
    return JSONResponse({"message": "TMed-QA API Server Running. static/index.html not found."})
