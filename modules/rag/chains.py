# modules/rag/chains.py
import os
from functools import lru_cache
from operator import itemgetter
from typing import List, Optional, Sequence, Tuple

import numpy as np
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import Tool

from modules.settings import RERANKER_MAX_LENGTH, RERANKER_MODEL_NAME, RETRIEVAL_K
from modules.text_utils import clean_mojibake_label, friendly_source_name


def _enabled(name: str, default: str = "true") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _sigmoid(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _reranker_device() -> str:
    configured = os.getenv("RERANKER_DEVICE", "").strip().lower()
    if configured:
        return configured
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


@lru_cache(maxsize=1)
def get_reranker():
    if not _enabled("RERANKER_ENABLED", default="true"):
        print("[INFO] Re-ranker disabled via RERANKER_ENABLED=false; using RRF fallback.")
        return None

    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        print(f"[WARNING] Re-ranker unavailable: {exc}")
        return None

    model_name = os.getenv("RERANKER_MODEL_NAME", RERANKER_MODEL_NAME).strip() or RERANKER_MODEL_NAME
    max_length = int(os.getenv("RERANKER_MAX_LENGTH", str(RERANKER_MAX_LENGTH)))
    local_only = _enabled("RERANKER_LOCAL_FILES_ONLY", default="false")
    device = _reranker_device()

    print(f"[INIT] Loading Cross-Encoder Re-ranker: {model_name} (device={device}, max_length={max_length})...")
    try:
        return CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
            local_files_only=local_only,
        )
    except TypeError:
        try:
            return CrossEncoder(model_name, device=device, max_length=max_length)
        except Exception as exc:
            print(f"[WARNING] Re-ranker could not be loaded ({exc}); falling back to RRF ranking.")
            return None
    except Exception as exc:
        print(f"[WARNING] Re-ranker could not be loaded ({exc}); falling back to RRF ranking.")
        return None


def clear_reranker_cache() -> None:
    get_reranker.cache_clear()


def _is_already_sigmoid(reranker) -> bool:
    act = getattr(reranker, "activation_fn", None) or getattr(reranker, "default_activation_function", None)
    if act is None:
        return False
    return "sigmoid" in type(act).__name__.lower()


def rerank_documents(
    question: str,
    documents: Sequence[Document],
    batch_size: int = 16,
) -> Optional[List[Tuple[Document, float, float]]]:
    """Batch-score candidate documents with the Cross-Encoder reranker.

    Returns:
        Sorted list of (Document_copy_with_scores, normalized_score, raw_score),
        or None if the reranker is disabled or failed (signaling RRF fallback).
    """
    reranker = get_reranker()
    if reranker is None:
        return None

    doc_list = list(documents or [])
    if not doc_list:
        return []

    pairs = [(question, getattr(doc, "page_content", str(doc)) or "") for doc in doc_list]
    try:
        try:
            raw_scores = reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        except TypeError:
            raw_scores = reranker.predict(pairs)
    except Exception as exc:
        print(f"[WARNING] Batch re-ranker scoring failed ({exc}); falling back to RRF ranking.")
        return None

    raw_array = np.asarray(raw_scores, dtype=np.float64).ravel()
    if raw_array.shape[0] != len(doc_list):
        print("[WARNING] Re-ranker output length mismatch; falling back to RRF ranking.")
        return None

    # sentence-transformers CrossEncoder applies Sigmoid() by default for 1-logit rerankers.
    # Avoid double-sigmoid (which would map 0.0 to 0.5 and break CRAG web-search routing).
    if _is_already_sigmoid(reranker) and np.all((raw_array >= 0.0) & (raw_array <= 1.0)):
        norm_array = raw_array
    else:
        norm_array = _sigmoid(raw_array)

    ranked: List[Tuple[Document, float, float]] = []
    for doc, norm_score, raw_score in zip(doc_list, norm_array.tolist(), raw_array.tolist()):
        metadata = dict(getattr(doc, "metadata", {}) or {})
        metadata["rerank_score"] = round(float(norm_score), 4)
        metadata["rerank_raw_score"] = round(float(raw_score), 4)
        scored_doc = Document(page_content=doc.page_content, metadata=metadata)
        ranked.append((scored_doc, float(norm_score), float(raw_score)))

    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked


def rerank_score(question: str, document: str) -> Optional[float]:
    reranker = get_reranker()
    if reranker is None:
        return None

    try:
        return float(reranker.predict([(question, document)])[0])
    except Exception as exc:
        print(f"[WARNING] Re-ranker scoring failed: {exc}")
        return None


# --- CHAINS ---
def format_chat_history(history, summary: str = "", max_chars_per_turn: int = 320) -> str:
    lines: List[str] = []
    if summary and summary.strip():
        lines.append(f"[Tóm tắt trước đó]: {summary.strip()}")
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = " ".join(str(item.get("content") or "").split())
        if not content:
            continue
        if len(content) > max_chars_per_turn:
            content = content[: max_chars_per_turn - 3].rstrip() + "..."
        prefix = "User" if role == "user" else "Assistant"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines).strip()


def build_contextualizer(llm):
    sys_prompt = """
You rewrite follow-up questions into standalone Vietnamese traditional medicine (YHCT) search queries using chat history.
Rules:
- Resolve pronouns or omitted subjects (e.g. "nó", "bệnh này", "bài thuốc đó") using chat_history.
- Preserve exact Vietnamese medical terms and diacritics.
- If the latest question changes topic or is already self-contained, return it unchanged.
- Do NOT answer the question. Return ONLY the standalone question.
"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", sys_prompt),
        ("human", "Chat history:\n{chat_history}\n\nLatest question:\n{question}\n\nStandalone question:"),
    ])
    return prompt | llm | StrOutputParser()


def build_planner(llm):
    sys_prompt = """
You are a query planner for a Vietnamese Traditional Medicine (YHCT) RAG system covering 3 textbook groups:
- "noi_khoa": Internal Medicine YHCT (adult diseases, Thương hàn, Thấp tim, Trúng phong, Cao huyết áp, Tiêu chảy người lớn, etc.)
- "nhi_khoa": Pediatrics YHCT (children/infants: trẻ, bé, tháng tuổi, kinh phong, chỉ văn tay, tiêu chảy trẻ em, sốt xuất huyết trẻ em, etc.)
- "ngu_quan": ENT, Eyes, Mouth, Skin YHCT (mắt, ngũ luân, nội chướng, tai, viêm tai giữa, Menier, mũi, họng, bạch hầu, nhũ nga, chàm bìu, vẩy nến, etc.)

Return ONLY a valid JSON object (no markdown fences, no commentary) with this exact schema:
{{
  "intent": "chitchat" or "medical",
  "audience": "pediatric" or "general",
  "sub_queries": [
    {{"query": "concise Vietnamese search query preserving medical terms & diacritics", "book_filter": "noi_khoa" | "nhi_khoa" | "ngu_quan" | null}}
  ]
}}

Rules:
- Set "audience": "pediatric" if the question mentions trẻ, bé, trẻ em, tháng tuổi, or nhi khoa; else "general".
- Decompose complex questions into 2 to 4 focused sub_queries (max 4) when the question compares 2+ diseases/books, asks multiple independent clinical aspects, or lists multiple formulas/contraindications.
- If the question explicitly compares two textbooks (e.g. "Nội khoa YHCT" vs "Nhi khoa YHCT"), emit a separate sub_query for each textbook with its exact "book_filter".
- If the question is pediatric and does NOT ask about adult books, set "book_filter": "nhi_khoa" on pediatric sub_queries.
- Keep simple single-topic questions as 1 sub_query.
- Preserve exact Vietnamese medical terms, herbs, and formula names.
"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", sys_prompt),
        ("human", "Question:\n{question}\n\nJSON plan:"),
    ])
    return prompt | llm | StrOutputParser()


def build_rewriter(llm):
    sys_prompt = """
Rewrite the user question into a concise search query.
Preserve Vietnamese medical terms exactly when present, including accents.
Do not translate the key term. Return only the rewritten query.
"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", sys_prompt),
        ("human", "Question:\n{question}\n\nImproved search query:"),
    ])
    return prompt | llm | StrOutputParser()


def build_generator(llm, max_docs: Optional[int] = None):
    prompt_text = """
You are a precise Vietnamese traditional medicine (YHCT) question-answering assistant.
Use ONLY the provided Context for all medical facts, symptoms, formulas, and dosages. Do not use outside knowledge.
You may use Conversation History only to maintain continuity and avoid repeating yourself, never as a medical source.
If the Context is not enough, say exactly:
"Tài liệu hiện tại không chứa đủ thông tin chính xác để trả lời câu hỏi này."

Rules:
- Answer in the same language as the user's question. If the question is Vietnamese, answer in Vietnamese.
- Be concise, practical, and faithful to the retrieved context.
- Do not confuse similar medical terms. For example, "chung ung" is not "ung thu", and "chung ty" is not "chung te".
- Cite the most relevant source markers such as [1], [2] when making claims.
- Do not provide diagnosis, prescription, or dosage advice beyond what the context directly supports.
- Do NOT append a medical disclaimer ("Lưu ý:...") or a "Nguồn:" / "Sources:" list at the end; the system appends them automatically.
{safety_note}
Conversation History:
{chat_history}

Context:
{context}

Question:
{question}

Answer:
"""
    prompt = ChatPromptTemplate.from_template(prompt_text)

    def format_context(docs):
        # Allow up to 8 expanded blocks for multi-part queries while respecting explicit max_docs.
        base_limit = max_docs if max_docs is not None else max(8, int(os.getenv("RETRIEVAL_K", str(RETRIEVAL_K))))
        formatted = []
        for index, doc in enumerate((docs or [])[:base_limit], start=1):
            metadata = getattr(doc, "metadata", {}) or {}
            raw_source = metadata.get("source") or metadata.get("title") or metadata.get("disease") or "unknown source"
            source = friendly_source_name(raw_source)
            section = clean_mojibake_label(metadata.get("section") or metadata.get("title") or "", fallback="")
            label = f"[{index}] {source}"
            if section:
                label += f" - {section}"
            formatted.append(f"{label}\n{doc.page_content}")
        return "\n\n".join(formatted)

    def format_safety_note(payload):
        if str(payload.get("audience") or "").lower() == "pediatric":
            return (
                "- PEDIATRIC SAFETY: The patient is a child/infant. Prioritize dosages and contraindications from 'Nhi Khoa YHCT'. "
                "NEVER apply an adult dosage from 'Nội Khoa' to a child without explicitly warning that the source is an adult dosage and NOT a pediatric dosage.\n"
            )
        return ""

    return (
        {
            "context": (itemgetter("context") | RunnableLambda(format_context)),
            "question": itemgetter("question"),
            "chat_history": RunnableLambda(lambda payload: payload.get("chat_history") or "(Không có)"),
            "safety_note": RunnableLambda(format_safety_note),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


# --- TOOLS ---
def build_search_tool():
    ddg_search = DuckDuckGoSearchResults(backend="api", num_results=3)
    return Tool(name="web_search", func=ddg_search.invoke, description="Search internet")


# Backward-compatible aliases.
_flag_enabled = _enabled
get_cross_encoder_reranker = get_reranker
get_reranker_model = get_reranker
score_with_cross_encoder = rerank_score
get_rerank_score = rerank_score
build_query_rewriter = build_rewriter
build_rewriter_chain = build_rewriter
build_answer_generator = build_generator
build_generator_chain = build_generator
build_duckduckgo_search_tool = build_search_tool
build_web_search_tool = build_search_tool
