import json
import math
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from langchain_core.documents import Document
from scipy import sparse

from modules.settings import (
    EMBEDDING_ARTIFACTS_DIR,
    EMBEDDING_RUN_DIR,
    RERANK_CANDIDATE_K,
    RRF_CANDIDATE_K,
)

REQUIRED_ARTIFACT_FILES = (
    "manifest.json",
    "chunks.jsonl",
    "dense.npy",
    "sparse_bm25.npz",
    "sparse_config.json",
)


def _is_complete_run_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    for filename in REQUIRED_ARTIFACT_FILES:
        if not (path / filename).is_file():
            return False
    try:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    return manifest.get("status") == "complete"


def find_latest_embedding_run(
    artifacts_dir: Optional[Path] = None,
    explicit_run_dir: Optional[str] = None,
) -> Optional[Path]:
    """Resolve the explicit or latest completed run directory under Data/embedding."""
    configured_run = (
        explicit_run_dir
        if explicit_run_dir is not None
        else os.getenv("EMBEDDING_RUN_DIR", EMBEDDING_RUN_DIR)
    ).strip()
    if configured_run:
        candidate = Path(configured_run)
        if _is_complete_run_dir(candidate):
            return candidate
        print(f"[WARNING] Configured EMBEDDING_RUN_DIR is missing or incomplete: {candidate}")
        return None

    root = Path(artifacts_dir) if artifacts_dir is not None else Path(
        os.getenv("EMBEDDING_ARTIFACTS_DIR", str(EMBEDDING_ARTIFACTS_DIR))
    )
    if not root.exists():
        return None

    for candidate in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True):
        if _is_complete_run_dir(candidate):
            return candidate
    return None


def _normalize_text(text: str, form: str = "NFC", lowercase: bool = True) -> str:
    value = unicodedata.normalize(form or "NFC", text or "")
    return value.lower() if lowercase else value


def _l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0, norms, 1.0)
    return (matrix / safe_norms).astype(np.float32, copy=False)


def _l2_normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        return vector.astype(np.float32, copy=False)
    return (vector / norm).astype(np.float32, copy=False)


def _record_to_document(record: Dict[str, Any]) -> Document:
    heading_path = record.get("heading_path") or []
    section = " > ".join(str(item).strip() for item in heading_path if str(item).strip())
    source = unicodedata.normalize("NFC", str(record.get("source") or "").strip())
    content = str(record.get("text") or record.get("embedding_text") or "").strip()
    metadata = {
        "chunk_id": str(record.get("chunk_id") or ""),
        "source": source,
        "section": section,
        "kind": str(record.get("kind") or "text"),
        "strategy": str(record.get("strategy") or ""),
        "section_index": record.get("section_index"),
        "part_index": record.get("part_index"),
        "token_count": record.get("token_count"),
    }
    return Document(page_content=content, metadata=metadata)


SUBSECTION_HEADINGS = {
    "đại cương", "đại cương:", "nguyên nhân", "nguyên nhân:", "nguyên nhân gây bệnh",
    "triệu chứng", "triệu chứng:", "chứng trị", "chứng trị:", "điều trị", "điều trị:",
    "phép trị", "phép điều trị", "biện chứng", "phòng bệnh", "phụ phương",
    "bệnh sinh", "biến chứng", "chẩn đoán", "phân loại", "thể bệnh", "tóm tắt",
    "mục lục", "lời nói đầu", "dẫn nhập",
}


def _enrich_parent_headings(documents: List[Document]) -> List[Document]:
    """Propagate parent disease headings (e.g. 'TRÚNG THỬ (SAY NẮNG)') to orphan child chunks
    like 'ĐẠI CƯƠNG' / 'CHỨNG TRỊ' that lost their disease context during flat heading extraction."""
    current_source = None
    active_parent = ""

    for doc in documents:
        meta = getattr(doc, "metadata", {}) or {}
        source = meta.get("source") or ""
        if source != current_source:
            current_source = source
            active_parent = ""

        section = str(meta.get("section") or "").strip()
        kind = str(meta.get("kind") or "text")
        top_part = section.split(" > ")[0].strip() if section else ""
        top_norm = _normalize_text(top_part, lowercase=True).rstrip(":")

        if kind == "heading":
            candidate = (doc.page_content or section).strip().splitlines()[0].strip()
            cand_norm = _normalize_text(candidate, lowercase=True).rstrip(":")
            if (
                candidate
                and 3 <= len(candidate) <= 90
                and cand_norm not in SUBSECTION_HEADINGS
                and not cand_norm.startswith(("chương ", "phần ", "quyển ", "trang "))
            ):
                active_parent = candidate
            continue

        if active_parent and top_norm in SUBSECTION_HEADINGS:
            if _normalize_text(active_parent, lowercase=True) not in _normalize_text(section, lowercase=True):
                new_section = f"{active_parent} > {section}" if section else active_parent
                meta["section"] = new_section
                meta["parent_heading"] = active_parent
                # Prepend parent context to content only when the disease title is absent from the body,
                # so Cross-Encoder Reranker and LLM Generator both see which disease this chunk belongs to.
                parent_lead = active_parent.split("(")[0].strip()
                if parent_lead and _normalize_text(parent_lead, lowercase=True) not in _normalize_text(doc.page_content[:250], lowercase=True):
                    doc.page_content = f"[{active_parent} - {section}]\n{doc.page_content}"

    return documents


def _is_disease_boundary_heading(doc: Document) -> bool:
    meta = getattr(doc, "metadata", {}) or {}
    if str(meta.get("kind") or "text") != "heading":
        return False
    first_line = (doc.page_content or str(meta.get("section") or "")).strip().splitlines()[0].strip()
    norm = _normalize_text(first_line, lowercase=True).rstrip(":")
    if not norm or norm in SUBSECTION_HEADINGS:
        return False
    # Ignore short formula-like headings (e.g. "BỘT ỈA CHẢY HÀN", "BÀI 1") so formulas stay attached.
    if norm.startswith(("bài ", "phương ", "bột ", "hoàn ", "thang ", "tán ", "cao ")):
        return False
    return 3 <= len(first_line) <= 90


def _strip_synthetic_header(text: str) -> str:
    if text.startswith("[") and "]\n" in text[:160]:
        return text.split("]\n", 1)[1]
    return text


def _stitch_overlapping_texts(texts: Sequence[str], max_chars: int = 3600) -> str:
    """Join consecutive chunk texts while removing ~32-token overlap prefixes cleanly."""
    merged = ""
    for idx, raw in enumerate(texts):
        part = (raw or "").strip()
        if not part:
            continue
        if idx > 0:
            part = _strip_synthetic_header(part).strip()
        if not merged:
            merged = part
            continue

        # Detect suffix-prefix overlap (at least 20 chars) in the trailing window.
        tail = merged[-360:]
        head = part[:360]
        overlap_len = 0
        max_check = min(len(tail), len(head))
        for length in range(max_check, 19, -1):
            if tail[-length:] == head[:length]:
                overlap_len = length
                break

        addition = part[overlap_len:].lstrip()
        if not addition:
            continue
        candidate = f"{merged}\n\n{addition}"
        if len(candidate) > max_chars:
            remaining = max_chars - len(merged) - 2
            if remaining > 80:
                merged = f"{merged}\n\n{addition[:remaining].rstrip()}..."
            break
        merged = candidate
    return merged


class ArtifactHybridStore:
    """In-memory hybrid store backed by precomputed BM25 + Dense artifacts from Data/embedding."""

    def __init__(
        self,
        run_dir: Path,
        manifest: Dict[str, Any],
        documents: List[Document],
        dense: np.ndarray,
        sparse_bm25: sparse.csc_matrix,
        sparse_config: Dict[str, Any],
        embedding_model: Any = None,
        user_documents: Optional[Sequence[Document]] = None,
        bm25_idf: Optional[np.ndarray] = None,
    ):
        self.run_dir = Path(run_dir)
        self.manifest = manifest
        self.documents = _enrich_parent_headings(documents)
        for doc_idx, doc in enumerate(self.documents):
            doc.metadata["doc_index"] = doc_idx
        self.dense = dense
        self.sparse_bm25 = sparse_bm25
        self.sparse_config = sparse_config
        self.bm25_idf = bm25_idf
        self.embedding_model = embedding_model

        vectorizer_cfg = sparse_config.get("vectorizer") or {}
        self.lowercase = bool(vectorizer_cfg.get("lowercase", True))
        self.token_pattern = re.compile(vectorizer_cfg.get("token_pattern") or r"(?u)\b\w+\b")
        self.vocabulary: Dict[str, int] = sparse_config.get("vocabulary") or {}
        self.text_normalization = str(manifest.get("text_normalization") or "NFC")
        self.rrf_constant = int(manifest.get("rrf_constant") or 60)

        self.user_documents: List[Document] = list(user_documents or [])
        self.user_dense: Optional[np.ndarray] = None
        self.user_bm25_tokens: List[Dict[str, int]] = []
        self.user_doc_lengths: np.ndarray = np.array([], dtype=np.float32)
        self.user_avg_length: float = 0.0
        self.user_idf: Dict[str, float] = {}
        self._index_user_documents()

    @property
    def run_id(self) -> str:
        return str(self.manifest.get("run_id") or self.run_dir.name)

    @property
    def dense_model(self) -> str:
        return str(self.manifest.get("dense_model") or "")

    @property
    def strategy(self) -> str:
        return str(self.manifest.get("strategy") or "")

    @property
    def chunk_count(self) -> int:
        return len(self.documents) + len(self.user_documents)

    def _tokenize(self, text: str) -> List[str]:
        normalized = _normalize_text(text, form=self.text_normalization, lowercase=self.lowercase)
        return self.token_pattern.findall(normalized)

    def _index_user_documents(self) -> None:
        if not self.user_documents:
            return

        # Lexical BM25 index for uploaded documents so they compete cleanly with prebuilt corpus.
        doc_tf_list: List[Dict[str, int]] = []
        df_counts: Dict[str, int] = {}
        lengths = []
        for doc in self.user_documents:
            meta = getattr(doc, "metadata", {}) or {}
            header = " ".join(str(meta.get(k) or "") for k in ("title", "section"))
            tokens = self._tokenize(f"{header}\n{doc.page_content}")
            lengths.append(len(tokens))
            tf: Dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            doc_tf_list.append(tf)
            for tok in tf:
                df_counts[tok] = df_counts.get(tok, 0) + 1

        n_docs = len(self.user_documents)
        self.user_bm25_tokens = doc_tf_list
        self.user_doc_lengths = np.asarray(lengths, dtype=np.float32)
        self.user_avg_length = float(self.user_doc_lengths.mean()) if n_docs > 0 else 0.0
        self.user_idf = {
            tok: math.log1p((n_docs - df + 0.5) / (df + 0.5))
            for tok, df in df_counts.items()
        }

        if self.embedding_model is not None:
            try:
                texts = [doc.page_content for doc in self.user_documents]
                vectors = np.asarray(self.embedding_model.embed_documents(texts), dtype=np.float32)
                if vectors.ndim == 2 and vectors.shape[0] == len(self.user_documents):
                    self.user_dense = _l2_normalize_matrix(vectors)
            except Exception as exc:
                print(f"[WARNING] Could not embed uploaded user sources: {exc}")
                self.user_dense = None

    @classmethod
    def from_run_dir(
        cls,
        run_dir: Path,
        embedding_model: Any = None,
        user_documents: Optional[Sequence[Document]] = None,
    ) -> "ArtifactHybridStore":
        run_path = Path(run_dir)
        manifest = json.loads((run_path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            raise ValueError(f"Embedding run is not complete: {run_path}")

        documents: List[Document] = []
        with (run_path / "chunks.jsonl").open("r", encoding="utf-8") as handle:
            for line in handle:
                raw = line.strip()
                if not raw:
                    continue
                documents.append(_record_to_document(json.loads(raw)))

        dense = np.load(run_path / "dense.npy").astype(np.float32, copy=False)
        if dense.ndim != 2 or dense.shape[0] != len(documents):
            raise ValueError(
                f"Dense matrix shape {dense.shape} does not match chunk count {len(documents)}."
            )
        if not manifest.get("dense_normalized", True):
            dense = _l2_normalize_matrix(dense)

        sparse_bm25 = sparse.load_npz(run_path / "sparse_bm25.npz").tocsc()
        if sparse_bm25.shape[0] != len(documents):
            raise ValueError(
                f"Sparse matrix shape {sparse_bm25.shape} does not match chunk count {len(documents)}."
            )

        sparse_config = json.loads((run_path / "sparse_config.json").read_text(encoding="utf-8"))
        idf_path = run_path / "bm25_idf.npy"
        bm25_idf = np.load(idf_path).astype(np.float32, copy=False) if idf_path.is_file() else None
        return cls(
            run_dir=run_path,
            manifest=manifest,
            documents=documents,
            dense=dense,
            sparse_bm25=sparse_bm25,
            sparse_config=sparse_config,
            embedding_model=embedding_model,
            user_documents=user_documents,
            bm25_idf=bm25_idf,
        )

    def as_retriever(self, search_type=None, search_kwargs=None) -> "ArtifactHybridRetriever":
        return ArtifactHybridRetriever(self, search_kwargs or {})

    def expand_and_merge_neighbors(
        self,
        selected_docs: Sequence[Document],
        window_before: int = 1,
        window_after: int = 2,
        max_chars: int = 3600,
    ) -> List[Document]:
        """Asymmetric [-1, +2] neighbor window expansion locked by same_book (source)
        and disease-heading boundaries, with interval merging and overlap deduplication."""
        if not selected_docs or not self.documents:
            return list(selected_docs or [])

        n_docs = len(self.documents)
        passthrough: List[Tuple[float, int, Document]] = []
        intervals_by_source: Dict[str, List[Dict[str, Any]]] = {}

        for rank_idx, doc in enumerate(selected_docs):
            meta = getattr(doc, "metadata", {}) or {}
            doc_idx = meta.get("doc_index")
            score = float(meta.get("rerank_score") if meta.get("rerank_score") is not None else (meta.get("rrf_score") or 0.0))

            if not isinstance(doc_idx, int) or not (0 <= doc_idx < n_docs):
                passthrough.append((score, rank_idx, doc))
                continue

            anchor = self.documents[doc_idx]
            source = str(anchor.metadata.get("source") or "")
            anchor_parent = str(anchor.metadata.get("parent_heading") or "")

            # Expand backward up to window_before within same_book
            start = doc_idx
            for step in range(1, max(0, window_before) + 1):
                cand_idx = doc_idx - step
                if cand_idx < 0:
                    break
                cand = self.documents[cand_idx]
                if str(cand.metadata.get("source") or "") != source:
                    break
                if "mục lục" in _normalize_text(cand.page_content[:80], lowercase=True):
                    break
                if _is_disease_boundary_heading(cand):
                    break
                cand_parent = str(cand.metadata.get("parent_heading") or "")
                if anchor_parent and cand_parent and cand_parent != anchor_parent:
                    break
                start = cand_idx

            # Expand forward up to window_after within same_book
            end = doc_idx
            for step in range(1, max(0, window_after) + 1):
                cand_idx = doc_idx + step
                if cand_idx >= n_docs:
                    break
                cand = self.documents[cand_idx]
                if str(cand.metadata.get("source") or "") != source:
                    break
                if "mục lục" in _normalize_text(cand.page_content[:80], lowercase=True):
                    break
                if _is_disease_boundary_heading(cand):
                    break
                cand_parent = str(cand.metadata.get("parent_heading") or "")
                if anchor_parent and cand_parent and cand_parent != anchor_parent:
                    break
                end = cand_idx

            intervals_by_source.setdefault(source, []).append(
                {
                    "start": start,
                    "end": end,
                    "best_score": score,
                    "best_rank": rank_idx,
                    "best_meta": dict(meta),
                }
            )

        merged_blocks: List[Tuple[float, int, Document]] = list(passthrough)
        for source, raw_intervals in intervals_by_source.items():
            raw_intervals.sort(key=lambda item: (item["start"], item["end"]))
            merged: List[Dict[str, Any]] = []
            for item in raw_intervals:
                if not merged or item["start"] > merged[-1]["end"] + 1:
                    merged.append(dict(item))
                else:
                    cur = merged[-1]
                    cur["end"] = max(cur["end"], item["end"])
                    if item["best_score"] > cur["best_score"]:
                        cur["best_score"] = item["best_score"]
                        cur["best_rank"] = min(cur["best_rank"], item["best_rank"])
                        cur["best_meta"] = item["best_meta"]

            for block in merged:
                slice_texts = [
                    self.documents[i].page_content
                    for i in range(block["start"], block["end"] + 1)
                    if str(self.documents[i].metadata.get("kind") or "text") != "heading"
                    or len(self.documents[i].page_content.strip()) >= 20
                ]
                combined_text = _stitch_overlapping_texts(slice_texts, max_chars=max_chars)
                if not combined_text:
                    continue
                new_meta = dict(block["best_meta"])
                new_meta["expanded_range"] = f"{block['start']}-{block['end']}"
                new_meta["expanded_chunks"] = block["end"] - block["start"] + 1
                merged_blocks.append(
                    (block["best_score"], block["best_rank"], Document(page_content=combined_text, metadata=new_meta))
                )

        merged_blocks.sort(key=lambda item: (-item[0], item[1]))
        return [doc for _, _, doc in merged_blocks]


class ArtifactHybridRetriever:
    """BM25 + Dense + Exact-Phrase retriever fused with Reciprocal Rank Fusion (RRF)."""

    QUERY_STOPWORDS = {
        "là", "gì", "nghĩa", "của", "và", "với", "hay", "hoặc", "như", "thế", "nào",
        "các", "những", "một", "có", "được", "trong", "cho", "về", "hỏi", "hãy",
        "theo", "bị", "khi", "thì", "mà", "ở", "từ", "tại", "khác", "nhau", "giữa",
        "so", "sánh", "phân", "biệt", "nó", "này", "đó", "cách", "làm", "sao",
    }

    # Generic medical/domain question framing terms that appear in almost every chapter
    # and should not dominate exact-phrase matching over the actual disease term.
    DOMAIN_BOILERPLATE = {
        "y", "học", "cổ", "truyền", "yhct", "đông", "tây",
        "nguyên", "nhân", "điều", "trị", "chữa", "triệu", "chứng",
        "bệnh", "bài", "thuốc", "phương", "pháp", "phòng", "biểu", "hiện",
        "dấu", "hiệu", "nhi", "khoa", "nội",
    }

    DOSAGE_QUERY_TERMS = (
        "liều lượng", "liều dùng", "thành phần", "bài thuốc", "phương thuốc",
        "gia giảm", "cách dùng", "vị thuốc", "thang thuốc", "công thức",
    )

    DOSAGE_UNIT_RE = re.compile(
        r"\b\d+(?:[.,]\d+)?\s*(?:g|gam|gr|ml|lạng|đ\.?c|đồng\s+cân|viên|quả|thang)\b",
        flags=re.IGNORECASE,
    )

    @staticmethod
    def _matches_book_filter(source: str, book_filter: Optional[str]) -> bool:
        if not book_filter:
            return True
        bf = _normalize_text(book_filter, lowercase=True).strip()
        src = _normalize_text(source, lowercase=True)
        if bf in {"noi_khoa", "noikhoa", "nội khoa"}:
            return "noi khoa" in src or "noi-khoa" in src
        if bf in {"nhi_khoa", "nhikhoa", "nhi khoa"}:
            return "nhi khoa" in src or "nhi-khoa" in src
        if bf in {"ngu_quan", "nguquan", "ngũ quan"}:
            return "ngu quan" in src or "ngũ quan" in src or "quan.docx" in src
        return True

    def __init__(self, store: ArtifactHybridStore, search_kwargs: Optional[Dict[str, Any]] = None):
        cfg = search_kwargs or {}
        self.store = store
        self.k = int(cfg.get("k", RERANK_CANDIDATE_K))
        self.rrf_candidate_k = int(cfg.get("rrf_candidate_k", RRF_CANDIDATE_K))
        self.rrf_constant = int(cfg.get("rrf_constant", store.rrf_constant))
        self._dim_mismatch_warned = False
        self._doc_sources: List[str] = [
            str((getattr(d, "metadata", {}) or {}).get("source") or "")
            for d in (store.documents + store.user_documents)
        ]
        self._has_dosage: List[bool] = [
            bool(self.DOSAGE_UNIT_RE.search(d.page_content or ""))
            for d in (store.documents + store.user_documents)
        ]
        self._is_substantive: List[bool] = [
            (getattr(d, "metadata", {}) or {}).get("kind") != "heading"
            and len((d.page_content or "").strip()) >= 30
            and "mục lục" not in _normalize_text(d.page_content[:80], lowercase=True)
            for d in store.documents
        ] + [len((d.page_content or "").strip()) >= 15 for d in store.user_documents]
        self._lower_texts: List[str] = [
            _normalize_text(
                f"{(getattr(d, 'metadata', {}) or {}).get('section', '')}\n{d.page_content}",
                form=store.text_normalization,
                lowercase=True,
            )
            for d in store.documents
        ]
        self._lower_user_texts: List[str] = [
            _normalize_text(
                f"{(getattr(d, 'metadata', {}) or {}).get('section', '')}\n{d.page_content}",
                form=store.text_normalization,
                lowercase=True,
            )
            for d in store.user_documents
        ]

    def _content_tokens(self, query: str) -> List[str]:
        tokens = self.store._tokenize(query)
        filtered = [tok for tok in tokens if tok not in self.QUERY_STOPWORDS]
        return filtered or tokens

    def _token_idf(self, token: str) -> float:
        idx = self.store.vocabulary.get(token)
        if idx is not None and self.store.bm25_idf is not None and idx < self.store.bm25_idf.shape[0]:
            return float(self.store.bm25_idf[idx])
        return 2.0

    def _score_phrase(self, query: str) -> np.ndarray:
        tokens = self._content_tokens(query)
        # Focus phrase matching on domain-specific subject tokens (e.g. "trúng thử", "liệt dương")
        # rather than generic framing phrases like "điều trị theo y học cổ truyền".
        focused = [tok for tok in tokens if tok not in self.DOMAIN_BOILERPLATE]
        phrase_tokens = focused if len(focused) >= 2 else tokens
        n_base = len(self.store.documents)
        n_user = len(self.store.user_documents)
        scores = np.zeros(n_base + n_user, dtype=np.float32)
        if len(phrase_tokens) < 2:
            return scores

        phrases: List[Tuple[str, float]] = []
        for size in (3, 2):
            for i in range(len(phrase_tokens) - size + 1):
                sub = phrase_tokens[i : i + size]
                idf_weight = sum(self._token_idf(t) for t in sub)
                phrases.append((" ".join(sub), idf_weight))
        seen = set()
        unique_phrases = []
        for phrase, weight in phrases:
            if phrase not in seen:
                seen.add(phrase)
                unique_phrases.append((phrase, weight))

        all_texts = self._lower_texts + self._lower_user_texts
        for idx, text in enumerate(all_texts):
            if not self._is_substantive[idx]:
                continue
            s = 0.0
            for phrase, weight in unique_phrases:
                if phrase in text:
                    s += weight
                    if f"{phrase} là" in text[:450] or phrase in text[:120]:
                        s += weight * 0.6
            if s > 0.0:
                scores[idx] = s
        return scores

    def _score_bm25(self, query: str) -> Tuple[np.ndarray, np.ndarray]:
        tokens = self._content_tokens(query)
        focused = [tok for tok in tokens if tok not in self.DOMAIN_BOILERPLATE]
        # Keep both focused disease tokens and any remaining non-boilerplate terms;
        # dropping pure framing words like "y học cổ truyền" prevents boilerplate chapters from dominating.
        if focused:
            bm25_tokens = [tok for tok in tokens if tok not in {"y", "học", "cổ", "truyền", "yhct", "đông"}]
        else:
            bm25_tokens = tokens
        unique_tokens = list(dict.fromkeys(bm25_tokens))

        n_base = len(self.store.documents)
        base_scores = np.zeros(n_base, dtype=np.float32)
        cols = [self.store.vocabulary[tok] for tok in unique_tokens if tok in self.store.vocabulary]
        if cols:
            summed = self.store.sparse_bm25[:, cols].sum(axis=1)
            base_scores = np.asarray(summed, dtype=np.float32).ravel()

        n_user = len(self.store.user_documents)
        user_scores = np.zeros(n_user, dtype=np.float32)
        if n_user > 0 and unique_tokens and self.store.user_avg_length > 0:
            bm25_cfg = self.store.sparse_config.get("bm25") or {}
            k1 = float(bm25_cfg.get("k1", 1.2))
            b = float(bm25_cfg.get("b", 0.75))
            avg_dl = self.store.user_avg_length
            for idx, tf_map in enumerate(self.store.user_bm25_tokens):
                dl = float(self.store.user_doc_lengths[idx])
                score = 0.0
                for tok in unique_tokens:
                    tf = tf_map.get(tok, 0)
                    if tf <= 0:
                        continue
                    idf = self.store.user_idf.get(tok, 0.0)
                    score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_dl))
                user_scores[idx] = score

        return base_scores, user_scores

    def _score_dense(self, query: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.store.embedding_model is None:
            return None, None

        try:
            q_vec = np.asarray(self.store.embedding_model.embed_query(query), dtype=np.float32)
        except Exception as exc:
            print(f"[WARNING] Dense query embedding failed, falling back to BM25 only: {exc}")
            return None, None

        if q_vec.ndim != 1:
            q_vec = q_vec.ravel()
        q_vec = _l2_normalize_vector(q_vec)

        base_scores: Optional[np.ndarray] = None
        if q_vec.shape[0] == self.store.dense.shape[1]:
            base_scores = np.asarray(self.store.dense @ q_vec, dtype=np.float32).ravel()
        elif not self._dim_mismatch_warned:
            self._dim_mismatch_warned = True
            print(
                f"[WARNING] Query embedding dim ({q_vec.shape[0]}) != artifact dense dim "
                f"({self.store.dense.shape[1]}). Using BM25 branch only for prebuilt corpus."
            )

        user_scores: Optional[np.ndarray] = None
        if self.store.user_dense is not None and q_vec.shape[0] == self.store.user_dense.shape[1]:
            user_scores = np.asarray(self.store.user_dense @ q_vec, dtype=np.float32).ravel()

        return base_scores, user_scores

    @staticmethod
    def _top_indices(scores: np.ndarray, count: int, positive_only: bool = False) -> List[int]:
        if scores.size == 0 or count <= 0:
            return []
        if positive_only:
            valid = np.flatnonzero(scores > 0)
            if valid.size == 0:
                return []
            order = valid[np.argsort(-scores[valid])]
            return [int(i) for i in order[:count]]

        limit = min(count, scores.size)
        if limit == scores.size:
            order = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, limit - 1)[:limit]
            order = part[np.argsort(-scores[part])]
        return [int(i) for i in order]

    def _get_doc(self, global_idx: int) -> Document:
        n_base = len(self.store.documents)
        if global_idx < n_base:
            return self.store.documents[global_idx]
        return self.store.user_documents[global_idx - n_base]

    def invoke(
        self,
        question: str,
        book_filter: Optional[str] = None,
        audience: Optional[str] = None,
        k: Optional[int] = None,
    ) -> List[Document]:
        query = (question or "").strip()
        if not query:
            return []

        n_base = len(self.store.documents)
        n_user = len(self.store.user_documents)
        n_total = n_base + n_user
        if n_total == 0:
            return []

        limit_k = int(k) if k is not None else self.k
        allowed_mask: Optional[np.ndarray] = None
        if book_filter:
            allowed_mask = np.asarray(
                [self._matches_book_filter(src, book_filter) for src in self._doc_sources],
                dtype=bool,
            )
            if not allowed_mask.any():
                allowed_mask = None

        bm25_base, bm25_user = self._score_bm25(query)
        bm25_all = np.concatenate([bm25_base, bm25_user]) if n_user > 0 else bm25_base.copy()
        if allowed_mask is not None:
            bm25_all = np.where(allowed_mask, bm25_all, 0.0)

        dense_base, dense_user = self._score_dense(query)
        dense_all: Optional[np.ndarray] = None
        if dense_base is not None or dense_user is not None:
            dense_all = np.full(n_total, -1.0, dtype=np.float32)
            if dense_base is not None:
                dense_all[:n_base] = dense_base
            if dense_user is not None:
                dense_all[n_base:] = dense_user
            if allowed_mask is not None:
                dense_all = np.where(allowed_mask, dense_all, -1.0)

        bm25_ranks = self._top_indices(bm25_all, self.rrf_candidate_k, positive_only=True)
        dense_ranks = (
            self._top_indices(dense_all, self.rrf_candidate_k, positive_only=False)
            if dense_all is not None
            else []
        )
        phrase_all = self._score_phrase(query)
        if allowed_mask is not None:
            phrase_all = np.where(allowed_mask, phrase_all, 0.0)
        phrase_ranks = self._top_indices(phrase_all, self.rrf_candidate_k, positive_only=True)

        rrf_scores: Dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranks, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_constant + rank)
        for rank, idx in enumerate(dense_ranks, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_constant + rank)
        for rank, idx in enumerate(phrase_ranks, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.5 / (self.rrf_constant + rank)

        if not rrf_scores:
            return []

        q_lower = _normalize_text(query, lowercase=True)
        wants_dosage = any(term in q_lower for term in self.DOSAGE_QUERY_TERMS)
        is_pediatric = (audience or "").strip().lower() == "pediatric"

        for idx in list(rrf_scores.keys()):
            if wants_dosage and self._has_dosage[idx]:
                rrf_scores[idx] += 0.008
            if is_pediatric and not book_filter and self._matches_book_filter(self._doc_sources[idx], "nhi_khoa"):
                rrf_scores[idx] += 0.005

        ranked_indices = [
            idx
            for idx in sorted(
                rrf_scores.keys(),
                key=lambda idx: (
                    rrf_scores[idx],
                    float(bm25_all[idx]),
                    float(dense_all[idx]) if dense_all is not None else -1.0,
                ),
                reverse=True,
            )
            if self._is_substantive[idx]
        ][:limit_k]

        results: List[Document] = []
        for idx in ranked_indices:
            base_doc = self._get_doc(idx)
            metadata = dict(getattr(base_doc, "metadata", {}) or {})
            metadata["bm25_score"] = round(float(bm25_all[idx]), 4)
            metadata["dense_score"] = (
                round(float(dense_all[idx]), 4) if dense_all is not None else None
            )
            metadata["rrf_score"] = round(float(rrf_scores[idx]), 6)
            metadata["retrieval_method"] = "hybrid_rrf"
            results.append(Document(page_content=base_doc.page_content, metadata=metadata))
        return results
