import os
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from modules.memory.store import get_memory_store
from modules.models import load_embeddings, load_llm, load_planner_llm
from modules.observability.tracing import build_trace_config
from modules.rag.chains import build_contextualizer, build_generator, build_planner, build_rewriter
from modules.rag.graph import CRAGWorkflow
from modules.retrieval.artifact_store import ArtifactHybridStore, find_latest_embedding_run
from modules.retrieval.vector_store import create_vector_store, resolve_vector_store_backend
from modules.settings import RERANK_CANDIDATE_K, RRF_CANDIDATE_K, SIMILARITY_THRESHOLD


@lru_cache(maxsize=1)
def get_embedding_model():
    return load_embeddings()


@lru_cache(maxsize=1)
def get_vector_store():
    embeddings = get_embedding_model()
    store = create_vector_store(embeddings, force_rebuild=False)
    if store is None:
        raise RuntimeError(
            "Could not create or load vector store. Check Data/embedding or Data/ocr paths."
        )
    return store


@lru_cache(maxsize=1)
def get_retriever():
    store = get_vector_store()
    candidate_k = int(os.getenv("RERANK_CANDIDATE_K", str(RERANK_CANDIDATE_K)))
    rrf_candidate_k = int(os.getenv("RRF_CANDIDATE_K", str(RRF_CANDIDATE_K)))

    if isinstance(store, ArtifactHybridStore):
        return store.as_retriever(
            search_kwargs={"k": candidate_k, "rrf_candidate_k": rrf_candidate_k}
        )

    return store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": candidate_k, "score_threshold": SIMILARITY_THRESHOLD},
    )


@lru_cache(maxsize=1)
def get_llm():
    return load_llm()


@lru_cache(maxsize=1)
def get_planner_llm():
    return load_planner_llm()


def clear_retriever() -> None:
    get_retriever.cache_clear()
    get_vector_store.cache_clear()


def get_store_info() -> Dict[str, Any]:
    backend = resolve_vector_store_backend()
    info: Dict[str, Any] = {
        "vector_store_backend": backend,
        "embedding_run_id": None,
        "chunk_count": None,
    }
    if backend == "artifact":
        run_dir = find_latest_embedding_run()
        if run_dir is not None:
            info["embedding_run_id"] = run_dir.name
            try:
                import json

                manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                info["chunk_count"] = manifest.get("chunk_count")
            except Exception:
                pass
    return info


def rebuild_store() -> str:
    started = time.perf_counter()
    clear_retriever()
    embeddings = get_embedding_model()
    store = create_vector_store(embeddings, force_rebuild=True)
    if store is None:
        raise RuntimeError("Could not rebuild vector store. Check the Data directory and uploaded sources.")
    clear_retriever()
    elapsed = time.perf_counter() - started
    if isinstance(store, ArtifactHybridStore):
        return (
            f"Reloaded embedding artifact '{store.run_id}' + {len(store.user_documents)} uploaded chunk(s) "
            f"in {elapsed:.1f}s."
        )
    return f"Vector store rebuilt in {elapsed:.1f}s. The next question will use the refreshed index."


def build_workflow():
    llm = get_llm()
    planner_llm = get_planner_llm()
    workflow = CRAGWorkflow(
        retriever=get_retriever(),
        rewriter_chain=build_rewriter(llm),
        generator_chain=build_generator(llm),
        contextualizer_chain=build_contextualizer(llm),
        planner_chain=build_planner(planner_llm),
    )
    return workflow.compile()


def answer_question(
    question: str,
    session_id: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[Dict[str, Any], float]:
    started = time.perf_counter()
    chat_history: List[Dict[str, str]] = []
    summary = ""

    if session_id:
        mem = get_memory_store().get_context(session_id)
        chat_history = mem.get("recent_messages") or []
        summary = mem.get("summary") or ""
    if not chat_history and history:
        chat_history = list(history)[-8:]

    graph = build_workflow()
    trace_config = build_trace_config(
        session_id=session_id,
        trace_name="tmed_qa_chat",
        tags=["tmed-qa", "web-chat"],
    )
    result = graph.invoke(
        {
            "question": question,
            "standalone_question": question,
            "chat_history": chat_history,
            "conversation_summary": summary,
            "documents": [],
            "generation": "",
            "reranker_used": False,
        },
        config=trace_config,
    )
    return result, time.perf_counter() - started


# Backward-compatible names for older imports.
get_cached_retriever = get_retriever
clear_cached_retriever = clear_retriever
clear_retriever_cache = clear_retriever
rebuild_vector_store = rebuild_store
rebuild_vector_db = rebuild_store
build_crag_workflow = build_workflow
build_graph = build_workflow
answer_question_with_workflow = answer_question
invoke_question = answer_question
