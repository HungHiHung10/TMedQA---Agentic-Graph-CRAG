import re
from typing import Any, Dict, List

from modules.text_utils import clean_mojibake_label, friendly_source_name, normalize_for_search

VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]",
    flags=re.IGNORECASE,
)

ABSTENTION_PREFIX = "Tài liệu hiện tại không chứa đủ thông tin chính xác để trả lời câu hỏi này."

TRAILING_DISCLAIMER_RE = re.compile(
    r"\n*(?:---\s*\n*)?(?:Lưu ý|Note)\s*:\s*(?:Câu trả lời chỉ dùng để tham khảo|This answer is for reference)[^\n]*\s*$",
    flags=re.IGNORECASE,
)


def source_type(metadata: Dict[str, Any]) -> str:
    source = str(metadata.get("source", "")).lower()
    if "duckduckgo" in source or "web" in source:
        return "Web search"
    if source.startswith("user:"):
        return "Uploaded source"
    return "Local knowledge base"


def source_label(metadata: Dict[str, Any]) -> str:
    source = str(metadata.get("source", "")).strip()
    if source:
        return friendly_source_name(source)
    for key in ("title", "disease"):
        value = clean_mojibake_label(metadata.get(key, ""), fallback="")
        if value:
            return value
    return source_type(metadata)


def section_label(metadata: Dict[str, Any]) -> str:
    return clean_mojibake_label(metadata.get("section", ""), fallback="-")


def preview(text: str, limit: int = 260) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def is_vietnamese_text(text: str) -> bool:
    if not text:
        return True
    if VIETNAMESE_DIACRITIC_RE.search(text):
        return True
    normalized = normalize_for_search(text)
    common_words = {
        "la", "gi", "benh", "trieu", "dieu", "tri", "chung", "dau",
        "thuoc", "tre", "be", "uong", "chua", "khong", "co", "cua", "va", "voi",
    }
    tokens = set(normalized.split())
    return bool(tokens & common_words)


def is_pure_abstention(answer: str) -> bool:
    clean = " ".join((answer or "").strip().split())
    if not clean:
        return True
    return clean.lower() == ABSTENTION_PREFIX.lower()


def citation_label(metadata: Dict[str, Any], index: int) -> str:
    source = source_label(metadata)
    section = section_label(metadata)
    if section and section != "-":
        return f"[{index}] {source} - {section}"
    return f"[{index}] {source}"


def answer_footer(question: str, documents: List[Any], include_sources: bool = True) -> str:
    if is_vietnamese_text(question):
        disclaimer = (
            "Lưu ý: Câu trả lời chỉ dùng để tham khảo từ tài liệu đã nạp, "
            "không thay thế chẩn đoán hoặc điều trị của nhân viên y tế."
        )
        sources_title = "Nguồn"
    else:
        disclaimer = (
            "Note: This answer is for reference from the indexed sources only "
            "and does not replace medical diagnosis or treatment."
        )
        sources_title = "Sources"

    if not include_sources:
        return disclaimer

    lines = []
    seen = set()
    for index, doc in enumerate(documents or [], start=1):
        metadata: Dict[str, Any] = getattr(doc, "metadata", {}) or {}
        label = citation_label(metadata, index)
        if label in seen:
            continue
        seen.add(label)
        lines.append(label)
        if len(lines) >= 6:
            break

    if not lines:
        return disclaimer
    source_block = "\n".join(lines)
    return f"{disclaimer}\n\n{sources_title}:\n{source_block}"


def finalize_answer(question: str, answer: str, documents: List[Any]) -> str:
    answer = (answer or "").strip()
    if not answer:
        answer = "No answer was generated."
    # Strip any duplicate trailing disclaimer the LLM may have emitted on its own.
    answer = TRAILING_DISCLAIMER_RE.sub("", answer).strip()
    if "Sources:" in answer or "Nguon:" in answer or "Nguồn:" in answer:
        return answer
    include_sources = not is_pure_abstention(answer) and bool(documents)
    return f"{answer}\n\n---\n{answer_footer(question, documents, include_sources=include_sources)}"


def format_retrieved_sources(documents: List[Any]) -> List[List[str]]:
    rows = []
    for index, doc in enumerate(documents or [], start=1):
        metadata: Dict[str, Any] = getattr(doc, "metadata", {}) or {}
        content = getattr(doc, "page_content", str(doc)) or ""
        rows.append([
            str(index),
            source_type(metadata),
            source_label(metadata),
            section_label(metadata),
            preview(content),
            str(len(content)),
        ])
    return rows
