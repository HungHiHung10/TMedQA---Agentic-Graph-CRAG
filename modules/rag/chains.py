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

from modules.rag.api_reranker import (
    APIReranker,
    configured_api_reranker_specs,
    get_last_used_reranker,
)
from modules.settings import (
    RERANKER_BACKEND,
    RERANKER_MAX_LENGTH,
    RERANKER_MODEL_NAME,
    RETRIEVAL_K,
)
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


def _load_local_reranker():
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        print(f"[WARNING] Local Cross-Encoder unavailable: {exc}")
        return None

    model_name = os.getenv("RERANKER_MODEL_NAME", RERANKER_MODEL_NAME).strip() or RERANKER_MODEL_NAME
    max_length = int(os.getenv("RERANKER_MAX_LENGTH", str(RERANKER_MAX_LENGTH)))
    local_only = _enabled("RERANKER_LOCAL_FILES_ONLY", default="false")
    device = _reranker_device()

    print(f"[INIT] Loading Local Cross-Encoder Re-ranker: {model_name} (device={device}, max_length={max_length})...")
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


@lru_cache(maxsize=1)
def get_reranker():
    if not _enabled("RERANKER_ENABLED", default="true"):
        print("[INFO] Re-ranker disabled via RERANKER_ENABLED=false; using RRF fallback.")
        return None

    backend = os.getenv("RERANKER_BACKEND", RERANKER_BACKEND).strip().lower() or "auto"
    if backend in {"api", "auto"}:
        specs = configured_api_reranker_specs()
        if specs:
            api_reranker = APIReranker(specs=specs)
            print(f"[INIT] Using API Re-ranker chain: {api_reranker.summary}")
            return api_reranker
        if backend == "api":
            print("[WARNING] RERANKER_BACKEND=api but no JINA/COHERE/VOYAGE API keys found; falling back to local.")

    return _load_local_reranker()


def get_reranker_info() -> str:
    if not _enabled("RERANKER_ENABLED", default="true"):
        return "disabled"
    backend = os.getenv("RERANKER_BACKEND", RERANKER_BACKEND).strip().lower() or "auto"
    if backend in {"api", "auto"}:
        specs = configured_api_reranker_specs()
        if specs:
            return "api: " + ", ".join(f"{p}:{m}" for p, m, _, _ in specs)
    model_name = os.getenv("RERANKER_MODEL_NAME", RERANKER_MODEL_NAME).strip() or RERANKER_MODEL_NAME
    return f"local: {model_name}"


def clear_reranker_cache() -> None:
    get_reranker.cache_clear()


def _is_already_sigmoid(reranker) -> bool:
    act = getattr(reranker, "activation_fn", None) or getattr(reranker, "default_activation_function", None)
    if act is None:
        return False
    return "sigmoid" in type(act).__name__.lower()


def _normalize_rerank_scores(reranker, raw_array: np.ndarray) -> np.ndarray:
    # sentence-transformers CrossEncoder applies Sigmoid() by default for 1-logit rerankers.
    # Avoid double-sigmoid (which would map 0.0 to 0.5 and break CRAG web-search routing).
    if _is_already_sigmoid(reranker) and np.all((raw_array >= 0.0) & (raw_array <= 1.0)):
        return raw_array
    return _sigmoid(raw_array)


def _trim_for_rerank(doc: Document, max_chars: int = 1400) -> str:
    text = getattr(doc, "page_content", str(doc)) or ""
    if len(text) > max_chars:
        return text[:max_chars]
    return text


def _format_api_ranked(
    doc_list: List[Document],
    raw_scores: List[float],
    provider_key: str,
) -> List[Tuple[Document, float, float]]:
    ranked: List[Tuple[Document, float, float]] = []
    for doc, raw_score in zip(doc_list, raw_scores):
        # Clamp API relevance scores into [0, 1] (e.g. jina-reranker-v3 outputs slight negatives for OOS).
        norm_score = max(0.0, min(1.0, float(raw_score)))
        metadata = dict(getattr(doc, "metadata", {}) or {})
        metadata["rerank_score"] = round(norm_score, 4)
        metadata["rerank_raw_score"] = round(float(raw_score), 4)
        metadata["rerank_provider"] = provider_key
        scored_doc = Document(page_content=doc.page_content, metadata=metadata)
        ranked.append((scored_doc, norm_score, float(raw_score)))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked


def rerank_documents(
    question: str,
    documents: Sequence[Document],
    batch_size: int = 16,
) -> Optional[List[Tuple[Document, float, float]]]:
    """Score candidate documents using either the configured API reranker or local Cross-Encoder.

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

    if isinstance(reranker, APIReranker):
        texts = [_trim_for_rerank(doc, max_chars=2000) for doc in doc_list]
        res = reranker.score_documents(question, texts)
        if res is None:
            print("[WARNING] All API rerankers failed; falling back to RRF ranking.")
            return None
        raw_scores, provider_key = res
        return _format_api_ranked(doc_list, raw_scores, provider_key)

    pairs = [(question, _trim_for_rerank(doc)) for doc in doc_list]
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

    norm_array = _normalize_rerank_scores(reranker, raw_array)

    ranked: List[Tuple[Document, float, float]] = []
    for doc, norm_score, raw_score in zip(doc_list, norm_array.tolist(), raw_array.tolist()):
        metadata = dict(getattr(doc, "metadata", {}) or {})
        metadata["rerank_score"] = round(float(norm_score), 4)
        metadata["rerank_raw_score"] = round(float(raw_score), 4)
        metadata["rerank_provider"] = "local"
        scored_doc = Document(page_content=doc.page_content, metadata=metadata)
        ranked.append((scored_doc, float(norm_score), float(raw_score)))

    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked


def rerank_documents_multi(
    groups: Sequence[Tuple[str, Sequence[Document]]],
    batch_size: int = 16,
) -> Optional[List[List[Tuple[Document, float, float]]]]:
    """Score multiple (sub_query, docs) groups via concurrent API calls or one local batch pass."""
    reranker = get_reranker()
    if reranker is None:
        return None

    doc_lists: List[List[Document]] = [list(docs or []) for _, docs in groups]
    if not any(doc_lists):
        return [[] for _ in groups]

    if isinstance(reranker, APIReranker):
        api_groups = [
            (sub_q, [_trim_for_rerank(doc, max_chars=2000) for doc in dlist])
            for (sub_q, _), dlist in zip(groups, doc_lists)
        ]
        api_results = reranker.score_groups(api_groups)
        if api_results is None:
            print("[WARNING] Multi-group API reranker failed; falling back to RRF ranking.")
            return None
        return [
            _format_api_ranked(dlist, raw_scores, provider_key)
            for dlist, (raw_scores, provider_key) in zip(doc_lists, api_results)
        ]

    all_pairs: List[Tuple[str, str]] = []
    spans: List[Tuple[int, int]] = []
    for (sub_q, _), dlist in zip(groups, doc_lists):
        start = len(all_pairs)
        for doc in dlist:
            all_pairs.append((sub_q, _trim_for_rerank(doc)))
        spans.append((start, len(all_pairs)))

    try:
        try:
            raw_scores = reranker.predict(all_pairs, batch_size=batch_size, show_progress_bar=False)
        except TypeError:
            raw_scores = reranker.predict(all_pairs)
    except Exception as exc:
        print(f"[WARNING] Multi-group re-ranker scoring failed ({exc}); falling back to RRF ranking.")
        return None

    raw_array = np.asarray(raw_scores, dtype=np.float64).ravel()
    if raw_array.shape[0] != len(all_pairs):
        print("[WARNING] Multi-group re-ranker output length mismatch; falling back to RRF ranking.")
        return None

    norm_array = _normalize_rerank_scores(reranker, raw_array)

    grouped_results: List[List[Tuple[Document, float, float]]] = []
    for dlist, (start, end) in zip(doc_lists, spans):
        ranked: List[Tuple[Document, float, float]] = []
        for doc, norm_score, raw_score in zip(
            dlist,
            norm_array[start:end].tolist(),
            raw_array[start:end].tolist(),
        ):
            metadata = dict(getattr(doc, "metadata", {}) or {})
            metadata["rerank_score"] = round(float(norm_score), 4)
            metadata["rerank_raw_score"] = round(float(raw_score), 4)
            metadata["rerank_provider"] = "local"
            scored_doc = Document(page_content=doc.page_content, metadata=metadata)
            ranked.append((scored_doc, float(norm_score), float(raw_score)))
        ranked.sort(key=lambda item: item[1], reverse=True)
        grouped_results.append(ranked)

    return grouped_results


def rerank_score(question: str, document: str) -> Optional[float]:
    reranker = get_reranker()
    if reranker is None:
        return None

    if isinstance(reranker, APIReranker):
        res = reranker.score_documents(question, [document])
        if res is None or not res[0]:
            return None
        return max(0.0, min(1.0, float(res[0][0])))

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
- "noi_khoa": Internal Medicine YHCT (adult diseases, lý luận tạng tượng, bát pháp, Thương hàn, Viêm phổi, Xơ gan, Loét dạ dày, Viêm cầu thận, Hen suyễn, Rối loạn thần kinh tim, etc.)
- "nhi_khoa": Pediatrics YHCT (children/infants and childhood diseases: trẻ, bé, tháng tuổi, Sởi, Quai bị, Ho gà, Bạch hầu, Thủy đậu, Đái dầm, Suy dinh dưỡng, Kinh phong, Tiêu chảy trẻ em, Sốt xuất huyết trẻ em, etc.)
- "ngu_quan": ENT, Eyes, Mouth, Skin YHCT (mắt, teo dây thần kinh thị giác, ngũ luân, nội chướng, tai, điếc, Menier, mũi, họng, viêm họng, viêm amidan, nhũ nga, mày đay, chàm, vẩy nến, bệnh ngoài da, etc.)

Return ONLY a valid JSON object (no markdown fences, no commentary) with this exact schema:
{{
  "intent": "chitchat" or "medical",
  "audience": "pediatric" or "general",
  "sub_queries": [
    {{
      "query": "concise Vietnamese search query with proper diacritics preserving exact disease/herb/formula names",
      "aspect": "modern_medicine" | "acupuncture" | "modification" | "contraindication" | "formula" | "theory" | "general",
      "explicit_book": "noi_khoa" | "nhi_khoa" | "ngu_quan" | null,
      "hint_book": "noi_khoa" | "nhi_khoa" | "ngu_quan" | null
    }}
  ]
}}

Rules:
- ALWAYS restore accurate Vietnamese diacritics in "query" if the user wrote without accents.
- Set "audience": "pediatric" if the question mentions trẻ, bé, trẻ em, tháng tuổi, or nhi khoa; else "general".
- Decompose complex questions into 2 to 4 focused sub_queries (max 4) when comparing 2+ diseases/books, asking multiple independent clinical aspects, or listing multiple formulas/contraindications.
- Keep simple single-topic questions as 1 sub_query.
- "explicit_book": set ONLY when the user explicitly names a textbook in the prompt (e.g. "sách Nội khoa", "sách Nhi khoa", "sách Bệnh Ngũ Quan") for that sub_query. Otherwise MUST be null!
- "hint_book": your best soft textbook guess ("noi_khoa", "nhi_khoa", or "ngu_quan") when "explicit_book" is null. For childhood infectious/pediatric diseases (sởi, quai bị, ho gà, đái dầm, suy dinh dưỡng), prefer "nhi_khoa".
- "aspect": choose the most specific target aspect:
  - "modern_medicine": asks about Y học hiện đại / YHHĐ / tây y drugs (Digitalis, Corticoid, Hypothiazit, kháng sinh, etc.).
  - "acupuncture": asks about châm cứu, huyệt, tiến kim, vê kim, cứu.
  - "contraindication": asks about chống chỉ định, không nên dùng, cấm, lưu ý an toàn, phép hạ/thổ có được dùng không.
  - "modification": asks about gia giảm, gia thêm vị thuốc theo triệu chứng.
  - "formula": asks about thành phần, liều lượng, cách sắc/bào chế bài thuốc.
  - "theory": asks about lý luận cơ bản, tạng tượng, quan hệ biểu lý, âm dương ngũ hành.
  - "general": definitions, symptoms, general overview.
- Preserve exact Vietnamese medical terms, disease names, herbs, and formula names in every "query".
- CRITICAL FOR COMPARISONS: When comparing the SAME formula across 2+ diseases or textbooks (e.g. comparing "Bổ trung ích khí thang" for Disease A vs Disease B), EVERY sub_query MUST explicitly contain BOTH the exact formula name AND the exact disease name! Never drop the formula name or replace it with the disease name.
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
If the Context contains NO relevant information to answer ANY part of the question, say exactly:
"Tài liệu hiện tại không chứa đủ thông tin chính xác để trả lời câu hỏi này."
If the Context supports SOME parts of a multi-part or comparison question but lacks another part, ALWAYS answer every supported part completely with citations [1], [2] first, then briefly state which specific part is missing from the provided documents — NEVER refuse the entire question when at least one part is supported.

Rules:
- Answer in the same language as the user's question. If the question is Vietnamese, answer in Vietnamese.
- Be concise, practical, and faithful to the retrieved context.
- Do not confuse similar medical terms. For example, "chung ung" is not "ung thu", and "chung ty" is not "chung te".
- Cite the most relevant source markers such as [1], [2] when making claims.
- For multi-part comparisons, multi-disease, or fact-check questions, address each disease/claim explicitly one by one with its own citation (and if one specific part is missing from the context, note that part separately without discarding the supported parts).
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
