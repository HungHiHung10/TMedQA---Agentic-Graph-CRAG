# modules/rag/graph.py
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, TypedDict

from ddgs import DDGS
from langchain_core.documents import Document
from langgraph.graph import END, StateGraph

from modules.rag.chains import format_chat_history, rerank_documents, rerank_documents_multi
from modules.settings import RERANKER_SCORE_THRESHOLD, RETRIEVAL_K
from modules.text_utils import clean_mojibake_label, friendly_source_name

_DEFAULT_RERANK_DOCUMENTS = rerank_documents


class GraphState(TypedDict, total=False):
    question: str
    standalone_question: str
    comparison_queries: List[str]
    sub_query_plans: List[Dict[str, Optional[str]]]
    audience: str
    chat_history: List[Dict[str, str]]
    conversation_summary: str
    generation: str
    web_search_needed: str
    documents: List[Document]
    reranker_used: bool
    is_chitchat: bool


class CRAGWorkflow:
    def __init__(
        self,
        retriever,
        rewriter_chain,
        generator_chain,
        contextualizer_chain=None,
        planner_chain=None,
        top_k: Optional[int] = None,
        rerank_threshold: Optional[float] = None,
    ):
        self.retriever = retriever
        self.rewriter = rewriter_chain
        self.generator = generator_chain
        self.contextualizer = contextualizer_chain
        self.planner = planner_chain
        self.top_k = int(top_k) if top_k is not None else int(os.getenv("RETRIEVAL_K", str(RETRIEVAL_K)))
        self.rerank_threshold = (
            float(rerank_threshold)
            if rerank_threshold is not None
            else float(os.getenv("RERANKER_SCORE_THRESHOLD", str(RERANKER_SCORE_THRESHOLD)))
        )
        self.llm_failed = False
        self.enable_web_search = os.getenv("ENABLE_WEB_SEARCH", "false").strip().lower() in {
            "1", "true", "yes", "on"
        }

    CHITCHAT_MEDICAL_GUARD = {
        "benh", "chung", "trieu", "dieu", "tri", "thuoc", "thang", "hoan", "tan",
        "dau", "sot", "ho", "huyet", "mach", "mao", "trung", "tieu", "chay",
        "viem", "gan", "tim", "than", "mat", "tai", "mui", "hong", "tre", "be",
        "nhi", "khoa", "yhct", "dong", "chua", "uong", "lieu", "cham", "cuu",
    }

    CHITCHAT_PATTERNS = (
        r"^(?:xin\s+)?chao(?:\s+(?:ban|em|anh|chi|ad|bot|tmed|tmed\s*qa|moi\s+nguoi|buoi\s+\w+))?$",
        r"^(?:hello|hi|hey|yo|good\s+(?:morning|afternoon|evening))(?:\s+(?:there|bot|tmed|friend))?$",
        r"^(?:cam\s+on|thanks?|thank\s+you)(?:\s+\w+){0,3}$",
        r"^(?:tam\s+biet|bye|goodbye|see\s+you|hen\s+gap\s+lai)$",
        r"^(?:ban\s+la\s+ai|ban\s+ten\s+(?:la\s+)?gi|who\s+are\s+you|ban\s+(?:co\s+the\s+)?(?:lam|giup)\s+(?:duoc\s+)?gi)$",
        r"^(?:ok|oke|okay|duoc\s+roi|hieu\s+roi|tot\s+qua|tuyet\s+voi)$",
    )

    @classmethod
    def _is_chitchat(cls, question: str) -> bool:
        norm = cls._normalize(question)
        clean = re.sub(r"[^\w\s]", " ", norm)
        clean = re.sub(r"\s+", " ", clean).strip()
        if not clean:
            return True
        tokens = clean.split()
        if len(tokens) > 8:
            return False
        if any(tok in cls.CHITCHAT_MEDICAL_GUARD for tok in tokens):
            return False
        return any(re.match(pat, clean) for pat in cls.CHITCHAT_PATTERNS)

    @classmethod
    def _detect_audience(cls, question: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        combined = question or ""
        for item in (history or [])[-4:]:
            if isinstance(item, dict) and item.get("role") == "user":
                combined += " " + str(item.get("content") or "")
        norm = cls._normalize(combined)
        if re.search(r"\b(?:tre\s+em|tre\s+\d+|be\s+\d+|thang\s+tuoi|nhi\s+khoa|tre\s+nho|so\s+sinh|tre\s+bi)\b", norm):
            return "pediatric"
        return "general"

    @classmethod
    def _looks_unaccented_vietnamese(cls, question: str) -> bool:
        q = (question or "").strip()
        if not q or any(ord(ch) > 127 for ch in q):
            return False
        tokens = set(re.findall(r"[a-z]+", q.lower()))
        vn_ascii_markers = {
            "benh", "trieu", "chung", "dieu", "tri", "thuoc", "viem", "da", "day",
            "the", "han", "nhiet", "hu", "thuc", "khong", "nhu", "nao", "la", "gi",
            "co", "phai", "cach", "chua", "uong", "lieu", "bai", "thang", "nhi",
        }
        return len(tokens & vn_ascii_markers) >= 2

    @classmethod
    def _is_local_corpus_only(cls, question: str) -> bool:
        """Detect queries that explicitly restrict lookup to the loaded textbook/knowledge base
        (e.g. 'trong kho tài liệu của bạn', 'trong tài liệu', 'sách ghi liều thế nào')."""
        norm = cls._normalize(question)
        markers = (
            "kho tai lieu", "tai lieu cua ban", "trong tai lieu", "tai lieu da nap",
            "trong sach", "sach ghi", "giao trinh", "du lieu cua ban",
        )
        return any(m in norm for m in markers)

    @classmethod
    def _explicitly_mentioned_books(cls, question: str) -> set:
        norm = cls._normalize(question)
        mentioned = set()
        if "noi khoa" in norm:
            mentioned.add("noi_khoa")
        if "nhi khoa" in norm:
            mentioned.add("nhi_khoa")
        if "ngu quan" in norm:
            mentioned.add("ngu_quan")
        return mentioned

    @classmethod
    def _is_complex_query(cls, question: str) -> bool:
        q = (question or "").strip()
        if not q:
            return False
        if cls._looks_unaccented_vietnamese(q):
            return True
        if q.count("?") >= 2 or len(q.split()) >= 15:
            return True
        norm = cls._normalize(q)
        complex_markers = (
            "so sanh", "khac gi", "phan biet", "ngoai ra", "dong thoi",
            "nhung truong hop nao", "cac benh", "giua sach", "nhi khoa", "noi khoa", "ngu quan",
        )
        if any(m in norm for m in complex_markers):
            return True
        if q.count(",") >= 2 or ";" in q:
            return True
        return False

    @staticmethod
    def _parse_planner_json(raw: str) -> Optional[Dict[str, Any]]:
        text = (raw or "").strip()
        if not text:
            return None
        # Strip optional ```json ... ``` wrappers
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(text[start : end + 1])
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        return data

    def _build_query_plan(
        self,
        question: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        audience = self._detect_audience(question, history)
        valid_books = {"noi_khoa", "nhi_khoa", "ngu_quan"}
        valid_aspects = {
            "modern_medicine", "acupuncture", "modification",
            "contraindication", "formula", "theory", "general",
        }
        mentioned_books = self._explicitly_mentioned_books(question)

        if self.planner is not None and self._is_complex_query(question):
            print("[PROCESS] UNIFIED QUERY PLANNER (LLM JSON)")
            try:
                raw = self.planner.invoke({"question": question})
                parsed = self._parse_planner_json(raw)
                if parsed:
                    if str(parsed.get("intent") or "").lower() == "chitchat" and self._is_chitchat(question):
                        return {"is_chitchat": True, "audience": audience, "sub_query_plans": []}
                    planned_aud = str(parsed.get("audience") or "").lower()
                    if planned_aud in {"pediatric", "general"}:
                        audience = planned_aud
                    raw_subs = parsed.get("sub_queries") or []
                    plans: List[Dict[str, Optional[str]]] = []
                    for item in raw_subs[:4]:
                        if isinstance(item, dict):
                            sq = str(item.get("query") or "").strip()
                            raw_explicit = item.get("explicit_book") or item.get("book_filter")
                            raw_hint = item.get("hint_book")
                            exp_norm = str(raw_explicit).strip().lower() if raw_explicit else None
                            hint_norm = str(raw_hint).strip().lower() if raw_hint else None
                            if exp_norm not in valid_books:
                                exp_norm = None
                            if hint_norm not in valid_books:
                                hint_norm = None

                            # Hard book_filter when:
                            # 1) user explicitly named that textbook in the query (even if Planner left explicit_book null), OR
                            # 2) pediatric patient query (audience=='pediatric') targeting 'nhi_khoa'
                            #    with no adult/other textbook explicitly requested (pediatric safety!).
                            # Otherwise demote Planner guesses to soft hint_book to prevent false zeroing.
                            pediatric_nhi_lock = (
                                audience == "pediatric"
                                and not (mentioned_books - {"nhi_khoa"})
                                and (exp_norm == "nhi_khoa" or hint_norm == "nhi_khoa")
                            )
                            single_explicit_book = (
                                next(iter(mentioned_books)) if len(mentioned_books) == 1 else None
                            )
                            if exp_norm and exp_norm in mentioned_books:
                                hard_bf = exp_norm
                                soft_hb = None
                            elif single_explicit_book and (exp_norm is None or exp_norm == single_explicit_book):
                                hard_bf = single_explicit_book
                                soft_hb = None
                            elif pediatric_nhi_lock:
                                hard_bf = "nhi_khoa"
                                soft_hb = None
                            else:
                                hard_bf = None
                                soft_hb = hint_norm or exp_norm

                            asp_raw = str(item.get("aspect") or "").strip().lower()
                            aspect = asp_raw if asp_raw in valid_aspects else "general"
                            if sq:
                                plans.append(
                                    {
                                        "query": sq,
                                        "aspect": aspect,
                                        "book_filter": hard_bf,
                                        "hint_book": soft_hb,
                                    }
                                )
                        elif isinstance(item, str) and item.strip():
                            plans.append(
                                {"query": item.strip(), "aspect": "general", "book_filter": None, "hint_book": None}
                            )
                    if plans:
                        print(f"[INFO] Planner output: audience={audience}, sub_queries={plans}")
                        return {"is_chitchat": False, "audience": audience, "sub_query_plans": plans}
                else:
                    print(f"[WARNING] Unified Planner returned unparseable JSON ({len(raw or '')} chars); falling back.")
            except Exception as exc:
                print(f"[WARNING] Unified Planner failed, falling back to regex rules: {exc}")

        # Fast-path rule fallback (0ms)
        regex_subs = self._extract_comparison_queries(question)
        if regex_subs:
            plans = [
                {"query": sq, "aspect": "general", "book_filter": None, "hint_book": None}
                for sq in regex_subs[:4]
            ]
        else:
            plans = [{"query": question, "aspect": "general", "book_filter": None, "hint_book": None}]
        return {"is_chitchat": False, "audience": audience, "sub_query_plans": plans}

    def contextualize_query(self, state):
        self.llm_failed = False
        question = (state.get("question") or "").strip()
        if self._is_chitchat(question):
            return {
                "standalone_question": question,
                "is_chitchat": True,
                "audience": "general",
                "sub_query_plans": [],
            }

        history = state.get("chat_history") or []
        summary = state.get("conversation_summary") or ""
        standalone = question
        if (history or summary) and self.contextualizer is not None:
            formatted_history = format_chat_history(history, summary=summary)
            if formatted_history:
                print("\n[PROCESS] CONTEXTUALIZE QUERY (Memory)")
                try:
                    condensed = (
                        self.contextualizer.invoke({"chat_history": formatted_history, "question": question}) or ""
                    ).strip()
                    standalone = condensed or question
                except Exception as exc:
                    print(f"[WARNING] Query contextualization failed, using original question: {exc}")
                    standalone = question

        plan = self._build_query_plan(standalone, history=history)
        return {
            "standalone_question": standalone,
            "is_chitchat": plan["is_chitchat"],
            "audience": plan["audience"],
            "sub_query_plans": plan["sub_query_plans"],
            "comparison_queries": [p["query"] for p in plan["sub_query_plans"]] if len(plan["sub_query_plans"]) > 1 else [],
        }

    def route_intent(self, state):
        if state.get("is_chitchat"):
            return "chitchat_reply"
        return "retrieve_docs"

    def chitchat_reply(self, state):
        print("\n[PROCESS] CHITCHAT BYPASS (No Retrieval)")
        question = (state.get("question") or "").strip()
        norm = self._normalize(question)
        clean = re.sub(r"[^\w\s]", " ", norm).strip()

        if re.match(r"^(?:hello|hi|hey|yo|good\s+(?:morning|afternoon|evening)|who\s+are\s+you)", clean):
            reply = (
                "Xin chào! Mình là **TMed-QA**, trợ lý tra cứu **Y học Cổ truyền (YHCT)** dựa trên giáo trình chuẩn. "
                "Bạn có thể hỏi mình về định nghĩa bệnh chứng, triệu chứng, phép trị hoặc bài thuốc YHCT nhé."
            )
        elif re.match(r"^(?:cam\s+on|thanks?|thank\s+you)", clean):
            reply = "Không có gì! Nếu bạn cần tra cứu thêm về bệnh chứng, triệu chứng hay bài thuốc YHCT, cứ nhắn mình nhé."
        elif re.match(r"^(?:tam\s+biet|bye|goodbye|see\s+you|hen\s+gap\s+lai)", clean):
            reply = "Tạm biệt bạn! Chúc bạn nhiều sức khỏe. Hẹn gặp lại khi bạn cần tra cứu thêm kiến thức YHCT."
        elif re.match(r"^(?:ok|oke|okay|duoc\s+roi|hieu\s+roi|tot\s+qua|tuyet\s+voi)", clean):
            reply = "Vâng! Bạn cứ đặt câu hỏi tiếp theo về Y học Cổ truyền bất cứ lúc nào nhé."
        else:
            reply = (
                "Xin chào! Mình là **TMed-QA**, trợ lý AI hỗ trợ tra cứu **Y học Cổ truyền (YHCT)** "
                "(Nội khoa, Nhi khoa, Bệnh Ngũ quan). Bạn đang muốn tìm hiểu về bệnh chứng, triệu chứng hay bài thuốc nào?"
            )
        return {
            "generation": reply,
            "documents": [],
            "web_search_needed": "No",
            "reranker_used": False,
            "is_chitchat": True,
        }

    @staticmethod
    def _extract_comparison_queries(question: str) -> List[str]:
        """Decompose comparative ('A khác gì với B?') or compound multi-intent
        ('Trúng thử là gì? Nguyên nhân và cách điều trị...?') questions into focused sub-queries
        so short 256-token textbook chunks are reranked fairly per aspect."""
        clean = " ".join((question or "").strip().rstrip("?!.").split())
        if not clean:
            return []

        # 1. Comparative queries: compare 2 distinct diseases/concepts
        comp_patterns = [
            r"^so\s+sánh\s+(.+?)\s+(?:và|với)\s+(.+?)(?:\s+theo\s+.+)?$",
            r"^(.+?)\s+(?:khác\s+gì\s+(?:so\s+với|với)|khác\s+nhau\s+(?:thế\s+nào|như\s+thế\s+nào)\s+(?:so\s+với|với)|so\s+với)\s+(.+?)(?:\s+như\s+thế\s+nào|\s+theo\s+.+)?$",
            r"^phân\s+biệt\s+(.+?)\s+(?:và|với)\s+(.+?)(?:\s+theo\s+.+)?$",
        ]
        for pattern in comp_patterns:
            match = re.match(pattern, clean, flags=re.IGNORECASE)
            if match:
                left = match.group(1).strip(" ,:;\"'")
                right = match.group(2).strip(" ,:;\"'")
                if left and right and left.lower() != right.lower():
                    return [f"{left} là gì?", f"{right} là gì?"]

        # 2. Compound multi-intent medical queries (e.g. "X là gì? Nguyên nhân và cách điều trị...")
        multi_match = re.match(
            r"^(.+?)\s+(?:là\s+gì|nghĩa\s+là\s+gì)[\?\.\,\;\s]+(.+)$",
            clean,
            flags=re.IGNORECASE,
        )
        if multi_match:
            subject = multi_match.group(1).strip(" ,:;\"'")
            rest = multi_match.group(2).strip(" ,:;\"'")
            if subject and len(rest) >= 8:
                sub_qs = [f"{subject} là gì?"]
                rest_lower = rest.lower()
                if any(k in rest_lower for k in ("điều trị", "chữa", "bài thuốc", "phép trị")):
                    sub_qs.append(f"Cách điều trị {subject}")
                elif any(k in rest_lower for k in ("triệu chứng", "biểu hiện", "dấu hiệu")):
                    sub_qs.append(f"Triệu chứng của {subject}")
                elif "nguyên nhân" in rest_lower:
                    sub_qs.append(f"Nguyên nhân gây {subject}")
                else:
                    sub_qs.append(f"{subject}: {rest}")
                return sub_qs

        return []

    @staticmethod
    def _dedup_docs(docs: List[Document]) -> List[Document]:
        seen = set()
        unique: List[Document] = []
        for doc in docs:
            meta = getattr(doc, "metadata", {}) or {}
            key = meta.get("chunk_id") or (meta.get("source"), (doc.page_content or "")[:120])
            if key in seen:
                continue
            seen.add(key)
            unique.append(doc)
        return unique

    def _invoke_retriever(
        self,
        query: str,
        book_filter: Optional[str] = None,
        hint_book: Optional[str] = None,
        aspect: Optional[str] = None,
        audience: Optional[str] = None,
        k: Optional[int] = None,
    ) -> List[Document]:
        try:
            return self.retriever.invoke(
                query,
                book_filter=book_filter,
                hint_book=hint_book,
                aspect=aspect,
                audience=audience,
                k=k,
            )
        except TypeError:
            try:
                return self.retriever.invoke(query, book_filter=book_filter, audience=audience, k=k)
            except TypeError:
                return self.retriever.invoke(query)

    def retrieve_docs(self, state):
        query = state.get("standalone_question") or state["question"]
        audience = state.get("audience") or "general"
        sub_plans = state.get("sub_query_plans") or []
        if not sub_plans:
            comp_queries = self._extract_comparison_queries(query)
            if comp_queries:
                sub_plans = [
                    {"query": sq, "aspect": "general", "book_filter": None, "hint_book": None}
                    for sq in comp_queries
                ]
            else:
                sub_plans = [{"query": query, "aspect": "general", "book_filter": None, "hint_book": None}]

        print("\n[PROCESS] HYBRID RETRIEVAL (Stage 1)")
        if len(sub_plans) > 1:
            print(f"[INFO] Parallel retrieval for {len(sub_plans)} sub-queries...")
            per_sub_k = 6

            def _fetch(item):
                plan_idx, plan = item
                sq = plan["query"]
                bf = plan.get("book_filter")
                hb = plan.get("hint_book")
                asp = plan.get("aspect")
                sub_docs = self._invoke_retriever(
                    sq,
                    book_filter=bf,
                    hint_book=hb,
                    aspect=asp,
                    audience=audience,
                    k=per_sub_k,
                )
                tagged = []
                for d in sub_docs:
                    meta = dict(getattr(d, "metadata", {}) or {})
                    meta["sub_query"] = sq
                    meta["plan_index"] = plan_idx
                    if bf:
                        meta["book_filter"] = bf
                    if hb:
                        meta["hint_book"] = hb
                    tagged.append(Document(page_content=d.page_content, metadata=meta))
                return tagged

            merged: List[Document] = []
            with ThreadPoolExecutor(max_workers=min(4, len(sub_plans))) as pool:
                for batch in pool.map(_fetch, enumerate(sub_plans)):
                    merged.extend(batch)
            docs = self._dedup_docs(merged)
        else:
            plan = sub_plans[0]
            docs = self._invoke_retriever(
                plan["query"],
                book_filter=plan.get("book_filter"),
                hint_book=plan.get("hint_book"),
                aspect=plan.get("aspect"),
                audience=audience,
            )

        return {
            "documents": docs,
            "question": query,
            "standalone_question": query,
            "sub_query_plans": sub_plans,
            "comparison_queries": [p["query"] for p in sub_plans] if len(sub_plans) > 1 else [],
            "reranker_used": False,
        }

    def _expand_neighbors(self, docs: List[Document]) -> List[Document]:
        store = getattr(self.retriever, "store", None)
        if store is not None and hasattr(store, "expand_and_merge_neighbors"):
            return store.expand_and_merge_neighbors(docs, window_before=1, window_after=2)
        return docs

    def rerank_docs(self, state):
        print("[PROCESS] CROSS-ENCODER RERANKING (Stage 2)")
        question = state["question"]
        documents = state.get("documents", []) or []
        sub_plans = state.get("sub_query_plans") or []
        comp_queries = [p["query"] for p in sub_plans] if len(sub_plans) > 1 else (state.get("comparison_queries") or [])
        web_search = "No"

        if not documents:
            web_search = "Yes" if self.enable_web_search else "No"
            return {
                "documents": [],
                "question": question,
                "web_search_needed": web_search,
                "reranker_used": False,
            }

        # Stratified Top-K for multi-sub-query plans: allocate up to 2 chunks per sub-query
        # (dynamic cap up to 8) so rare keywords from one part never starve the other parts.
        if comp_queries:
            per_subject_k = 2
            dynamic_cap = min(8, max(self.top_k, per_subject_k * len(comp_queries)))
            selected: List[Document] = []
            reranker_any = False
            best_overall = 0.0
            max_bm25_overall = 0.0
            max_phrase_overall = 0.0
            max_dense_overall = 0.0

            groups: List[tuple] = []
            for plan_idx, sub_q in enumerate(comp_queries):
                sub_docs = [
                    d for d in documents if (getattr(d, "metadata", {}) or {}).get("plan_index") == plan_idx
                ]
                if not sub_docs:
                    sub_docs = [
                        d for d in documents if (getattr(d, "metadata", {}) or {}).get("sub_query") == sub_q
                    ] or documents
                groups.append((sub_q, sub_docs))

            # Batch all (sub_q, doc) pairs into ONE Cross-Encoder pass on CPU for speed
            # (falling back to per-group calls if rerank_documents is monkey-patched in tests).
            if rerank_documents is _DEFAULT_RERANK_DOCUMENTS:
                batched_ranked = rerank_documents_multi(groups)
            else:
                batched_ranked = [rerank_documents(sq, sdocs) for sq, sdocs in groups]

            if batched_ranked is None:
                for _, sub_docs in groups:
                    selected.extend(sub_docs[:per_subject_k])
            else:
                for (_, sub_docs), ranked_sub in zip(groups, batched_ranked):
                    if ranked_sub is None:
                        selected.extend(sub_docs[:per_subject_k])
                        continue
                    reranker_any = True
                    if ranked_sub:
                        best_overall = max(best_overall, ranked_sub[0][1])
                        top_metas = [(getattr(d, "metadata", {}) or {}) for d, _, _ in ranked_sub[:per_subject_k]]
                        max_bm25_overall = max(
                            max_bm25_overall,
                            max((float(m.get("bm25_score") or 0.0) for m in top_metas), default=0.0),
                        )
                        max_phrase_overall = max(
                            max_phrase_overall,
                            max((float(m.get("phrase_score") or 0.0) for m in top_metas), default=0.0),
                        )
                        max_dense_overall = max(
                            max_dense_overall,
                            max((float(m.get("dense_score") or 0.0) for m in top_metas), default=0.0),
                        )
                    support_floor = min(self.rerank_threshold, 0.15)
                    passed = [doc for doc, score, _ in ranked_sub if score >= support_floor][:per_subject_k]
                    if not passed and ranked_sub:
                        passed = [doc for doc, _, _ in ranked_sub[:per_subject_k]]
                    selected.extend(passed)

            selected = self._dedup_docs(selected)[:dynamic_cap]
            strong_local = (
                (best_overall >= 0.005 and max_bm25_overall >= 15.0)
                or (
                    best_overall >= 0.0005
                    and max_bm25_overall >= 22.0
                    and max_phrase_overall >= 35.0
                    and max_dense_overall >= 0.60
                )
                or (
                    len(comp_queries) >= 2
                    and best_overall >= 0.003
                    and (
                        max_bm25_overall >= 8.0
                        or max_phrase_overall >= 4.0
                        or max_dense_overall >= 0.55
                    )
                )
            )
            if reranker_any and best_overall < self.rerank_threshold and not strong_local:
                if self._is_local_corpus_only(question):
                    print("[INFO] Local-corpus-only query below threshold; skipping web search and abstaining cleanly.")
                    return {
                        "documents": [],
                        "question": question,
                        "web_search_needed": "No",
                        "reranker_used": True,
                    }
                if self.enable_web_search:
                    return {
                        "documents": [],
                        "question": question,
                        "web_search_needed": "Yes",
                        "reranker_used": True,
                    }
            return {
                "documents": self._expand_neighbors(selected),
                "question": question,
                "web_search_needed": "No",
                "reranker_used": reranker_any,
            }

        # Single-query branch: ALWAYS score against the normalized/accent-restored planner query
        # rather than raw unaccented user input (fixes Split-Brain scoring on unaccented Vietnamese).
        rerank_query = (
            sub_plans[0]["query"]
            if len(sub_plans) == 1 and sub_plans[0].get("query")
            else question
        )
        ranked = rerank_documents(rerank_query, documents)
        if ranked is None:
            # Safe fallback to Stage 1 RRF ranking when reranker is disabled/unavailable.
            print("[INFO] Reranker unavailable; falling back to top RRF candidates.")
            return {
                "documents": self._expand_neighbors(documents[: self.top_k]),
                "question": question,
                "web_search_needed": "No",
                "reranker_used": False,
            }

        top_score = ranked[0][1] if ranked else 0.0
        top_metas = [(getattr(doc, "metadata", {}) or {}) for doc, _, _ in ranked[: self.top_k]]
        max_bm25 = max((float(m.get("bm25_score") or 0.0) for m in top_metas), default=0.0)
        max_phrase = max((float(m.get("phrase_score") or 0.0) for m in top_metas), default=0.0)
        if top_score >= self.rerank_threshold:
            support_floor = min(self.rerank_threshold, 0.15)
            filtered_docs = [doc for doc, score, _ in ranked if score >= support_floor][: self.top_k]
        elif (top_score >= 0.005 and max_bm25 >= 15.0) or (top_score >= 0.015 and max_phrase >= 5.0):
            # Long multi-branch in-domain medical query: individual 256-token chunks score low
            # against the full compound prompt, but strong BM25/phrase confirms exact textbook presence.
            print(
                f"[INFO] Long in-domain query detected (rerank={top_score:.3f}, max_bm25={max_bm25:.1f}, "
                f"max_phrase={max_phrase:.1f}); keeping & expanding top local textbook chunks."
            )
            filtered_docs = [doc for doc, _, _ in ranked[: self.top_k]]
        else:
            filtered_docs = []

        if not filtered_docs:
            print(
                f"[INFO] Top rerank score ({top_score:.3f}) < threshold ({self.rerank_threshold:.3f})."
            )
            if self._is_local_corpus_only(question):
                print("[INFO] Local-corpus-only query below threshold; skipping web search and abstaining cleanly.")
                web_search = "No"
            elif self.enable_web_search:
                web_search = "Yes"
            else:
                print("[INFO] Web search disabled; keeping top reranked local candidates as fallback.")
                filtered_docs = [doc for doc, _, _ in ranked[: self.top_k]]

        if filtered_docs and web_search == "No":
            filtered_docs = self._expand_neighbors(filtered_docs)

        return {
            "documents": filtered_docs,
            "question": question,
            "web_search_needed": web_search,
            "reranker_used": True,
        }

    def rewrite_query(self, state):
        print("[PROCESS] REWRITE QUERY")
        try:
            if self.llm_failed:
                raise RuntimeError("LLM unavailable in this request")
            new_q = self.rewriter.invoke({"question": state["question"]})
        except Exception as exc:
            print(f"[WARNING] Query rewrite failed, using original question: {exc}")
            self.llm_failed = True
            new_q = state["question"]
        return {"documents": state["documents"], "question": new_q}

    def web_search(self, state):
        print("[PROCESS] WEB SEARCH (DuckDuckGo)")
        question = state["question"]
        documents = list(state.get("documents", []) or [])

        if not self.enable_web_search:
            print("[INFO] Web search disabled. Set ENABLE_WEB_SEARCH=true to enable it.")
            return {"documents": documents, "question": question}

        try:
            with DDGS() as ddg:
                results = list(ddg.text(question, max_results=3))

            if results:
                web_results_content = "\n\n".join(
                    f"Title: {item.get('title', '')}\n"
                    f"Link: {item.get('href', '')}\n"
                    f"Content: {item.get('body', item.get('snippet', ''))}"
                    for item in results
                )
            else:
                return {"documents": documents, "question": question}
        except Exception as exc:
            print(f"[ERROR] {exc}")
            return {"documents": documents, "question": question}

        documents.append(Document(page_content=web_results_content, metadata={"source": "duckduckgo_search"}))
        return {"documents": documents, "question": question}

    @staticmethod
    def _normalize(text):
        text = unicodedata.normalize("NFKC", text or "").lower()
        text = unicodedata.normalize("NFD", text)
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
        text = text.replace("\u0111", "d")
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _focus(cls, question):
        clean = re.sub(r"answer\s+in\s+english\s+only\.?", " ", question or "", flags=re.I).strip()
        normalized = cls._normalize(clean)
        match = re.search(r"(.+?)\s+(?:la\s+gi|nghia\s+la\s+gi)\??$", normalized, flags=re.I)
        if match:
            normalized_focus = match.group(1).strip(" ?:;,.\n\t")
            words = normalized_focus.split()
            original_words = re.findall(r"\w+", clean, flags=re.UNICODE)
            if len(original_words) >= len(words):
                return " ".join(original_words[: len(words)])
            return normalized_focus

        tokens = [
            tok for tok in re.findall(r"\w+", clean, flags=re.UNICODE)
            if cls._normalize(tok) not in {"la", "gi"}
        ]
        return " ".join(tokens[:3]).strip() or clean

    @classmethod
    def _excerpt(cls, text, focus):
        compact = " ".join((text or "").split())
        normalized_text = cls._normalize(compact)
        normalized_focus = cls._normalize(focus)
        index = normalized_text.find(normalized_focus) if normalized_focus else -1
        if index < 0:
            return compact[:900]

        start = max(0, index - 260)
        end = min(len(compact), index + 760)
        excerpt = compact[start:end]
        if start > 0:
            excerpt = "..." + excerpt
        if end < len(compact):
            excerpt += "..."
        return excerpt

    @classmethod
    def _source_label(cls, doc, index):
        metadata = getattr(doc, "metadata", {}) or {}
        source = friendly_source_name(
            metadata.get("source") or metadata.get("title") or metadata.get("disease") or "unknown source"
        )
        section = clean_mojibake_label(metadata.get("section", ""), fallback="")
        label = f"[{index}] {source}"
        if section:
            label += f" - {section}"
        return label

    @classmethod
    def _fallback_answer(cls, question, documents):
        if not documents:
            return (
                "LLM API \u0111ang l\u1ed7i v\u00e0 h\u1ec7 th\u1ed1ng ch\u01b0a t\u00ecm \u0111\u01b0\u1ee3c "
                "ng\u1eef c\u1ea3nh li\u00ean quan trong t\u00e0i li\u1ec7u."
            )

        focus = cls._focus(question)
        excerpts = []
        for index, doc in enumerate(documents[:4], start=1):
            text = doc.page_content or ""
            excerpt = cls._excerpt(text, focus)
            if excerpt:
                excerpts.append(f"- {cls._source_label(doc, index)}\n  {excerpt}")

        if not excerpts:
            return (
                "LLM API \u0111ang l\u1ed7i v\u00e0 h\u1ec7 th\u1ed1ng ch\u01b0a tr\u00edch xu\u1ea5t "
                "\u0111\u01b0\u1ee3c \u0111o\u1ea1n t\u00e0i li\u1ec7u li\u00ean quan."
            )

        if re.search(r"(?:l\u00e0 g\u00ec|la gi|ngh\u0129a l\u00e0 g\u00ec|nghia la gi)", question or "", flags=re.I):
            lead = (
                "LLM API \u0111ang l\u1ed7i n\u00ean h\u1ec7 th\u1ed1ng ch\u01b0a t\u1ed5ng h\u1ee3p "
                "\u0111\u01b0\u1ee3c c\u00e2u tr\u1ea3 l\u1eddi ho\u00e0n ch\u1ec9nh. "
                f"D\u01b0\u1edbi \u0111\u00e2y l\u00e0 c\u00e1c b\u1eb1ng ch\u1ee9ng li\u00ean quan nh\u1ea5t t\u1edbi '{focus}':\n\n"
            )
        else:
            lead = (
                "LLM API \u0111ang l\u1ed7i n\u00ean h\u1ec7 th\u1ed1ng tr\u1ea3 l\u1eddi theo d\u1ea1ng "
                f"tr\u00edch xu\u1ea5t t\u00e0i li\u1ec7u li\u00ean quan t\u1edbi '{focus}':\n\n"
            )

        return lead + "\n\n".join(excerpts)

    def generate_answer(self, state):
        print("[PROCESS] GENERATE")
        docs = state.get("documents") or []
        if not docs:
            return {
                "generation": "Tài liệu hiện tại không chứa đủ thông tin chính xác để trả lời câu hỏi này.",
                "documents": [],
            }
        history_text = format_chat_history(
            state.get("chat_history") or [],
            summary=state.get("conversation_summary") or "",
        )
        try:
            if self.llm_failed:
                raise RuntimeError("LLM unavailable in this request")
            gen = self.generator.invoke(
                {
                    "context": docs,
                    "question": state["question"],
                    "chat_history": history_text or "(Không có)",
                    "audience": state.get("audience") or "general",
                }
            )
        except Exception as exc:
            print(f"[WARNING] Generation failed, returning retrieval fallback: {exc}")
            self.llm_failed = True
            gen = self._fallback_answer(state["question"], docs)
        return {"generation": gen, "documents": docs}

    def route(self, state):
        if state["web_search_needed"] == "Yes":
            return "rewrite_query"
        return "generate_answer"

    def compile(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("contextualize_query", self.contextualize_query)
        workflow.add_node("chitchat_reply", self.chitchat_reply)
        workflow.add_node("retrieve_docs", self.retrieve_docs)
        workflow.add_node("rerank_docs", self.rerank_docs)
        workflow.add_node("rewrite_query", self.rewrite_query)
        workflow.add_node("web_search", self.web_search)
        workflow.add_node("generate_answer", self.generate_answer)

        workflow.set_entry_point("contextualize_query")
        workflow.add_conditional_edges(
            "contextualize_query",
            self.route_intent,
            {"chitchat_reply": "chitchat_reply", "retrieve_docs": "retrieve_docs"},
        )
        workflow.add_edge("chitchat_reply", END)
        workflow.add_edge("retrieve_docs", "rerank_docs")
        workflow.add_conditional_edges(
            "rerank_docs",
            self.route,
            {"rewrite_query": "rewrite_query", "generate_answer": "generate_answer"},
        )
        workflow.add_edge("rewrite_query", "web_search")
        workflow.add_edge("web_search", "generate_answer")
        workflow.add_edge("generate_answer", END)

        return workflow.compile()

    # Backward-compatible method names for older code paths.
    retrieve = retrieve_docs
    retrieve_documents = retrieve_docs
    grade_docs = rerank_docs
    grade_documents_hybrid = rerank_docs
    grade_retrieved_documents = rerank_docs
    rewrite_search_query = rewrite_query
    augment_with_web_search = web_search
    generate_grounded_answer = generate_answer
    decide_to_generate = route
    route_after_grading = route
    build = compile
    compile_workflow = compile
