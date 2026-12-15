import base64
import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional, Sequence

from modules.settings import (
    OPENROUTER_VISION_MODELS,
    PDF_MIN_TEXT_CHARS,
    PDF_OCR_DPI,
    PDF_OCR_MAX_PAGES,
    USER_SOURCES_DIR,
)

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_OPENAI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

OCR_SYSTEM_PROMPT = (
    "You are a high-precision Vietnamese medical OCR engine. "
    "Transcribe all visible text in the image verbatim in Vietnamese, preserving every diacritic, "
    "medical term, herb name, dosage, and heading structure using clean Markdown. "
    "Do not summarize, explain, translate, or add any commentary."
)

OCR_USER_PROMPT = (
    "Trích xuất nguyên văn toàn bộ nội dung tiếng Việt trong trang tài liệu này dưới dạng Markdown sạch. "
    "Giữ nguyên dấu tiếng Việt, tiêu đề mục, triệu chứng, bài thuốc và liều lượng. "
    "Chỉ trả về nội dung văn bản trích xuất, không thêm lời bình."
)


def _vision_models(models: Optional[Sequence[str]] = None) -> List[str]:
    if models is not None:
        return [m.strip() for m in models if m and m.strip()]
    raw = os.getenv("OPENROUTER_VISION_MODELS", "")
    if raw.strip():
        return [m.strip() for m in raw.split(",") if m.strip()]
    return list(OPENROUTER_VISION_MODELS)


def _file_sha256_prefix(path: Path, length: int = 12) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def _ocr_cache_path(pdf_path: Path) -> Path:
    cache_dir = USER_SOURCES_DIR / ".ocr_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in pdf_path.stem)[:60] or "doc"
    return cache_dir / f"{safe_stem}_{_file_sha256_prefix(pdf_path)}.txt"


def _extract_message_text(payload: dict) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = str(item.get("text") or "").strip()
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()
    return ""


def _call_vision_endpoint(
    url: str,
    api_key: str,
    model_id: str,
    image_url: str,
    extra_headers: Optional[dict] = None,
    timeout: float = 60.0,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "TMed-QA/2.0",
    }
    if extra_headers:
        headers.update(extra_headers)

    body = {
        "model": model_id,
        "temperature": 0,
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": OCR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": OCR_USER_PROMPT},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    return _extract_message_text(result)


def ocr_image_bytes_with_openrouter(
    image_bytes: bytes,
    models: Optional[Sequence[str]] = None,
    api_key: Optional[str] = None,
    timeout: float = 60.0,
    allow_gemini_fallback: bool = True,
) -> str:
    """Run OCR on a single PNG image via OpenRouter Vision model chain (with optional Gemini Vision fallback)."""
    key = (api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")).strip()
    model_chain = _vision_models(models)

    b64_image = base64.b64encode(image_bytes).decode("ascii")
    image_url = f"data:image/png;base64,{b64_image}"
    openrouter_headers = {
        "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "http://localhost"),
        "X-Title": os.getenv("OPENROUTER_APP_NAME", "TMed-QA"),
    }

    last_error: Optional[Exception] = None
    if key and model_chain:
        for model_id in model_chain:
            try:
                text = _call_vision_endpoint(
                    url=OPENROUTER_CHAT_URL,
                    api_key=key,
                    model_id=model_id,
                    image_url=image_url,
                    extra_headers=openrouter_headers,
                    timeout=timeout,
                )
                if text:
                    return text
                last_error = RuntimeError(f"Empty OCR content from {model_id}")
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="ignore")[:240]
                print(f"[WARNING] OpenRouter Vision OCR failed on '{model_id}' (HTTP {exc.code}): {detail}")
                last_error = exc
                if exc.code in {401, 402}:
                    # Auth/billing error applies to all models on this key; move on to fallback provider.
                    break
            except Exception as exc:
                print(f"[WARNING] OpenRouter Vision OCR failed on '{model_id}': {exc}")
                last_error = exc
    else:
        last_error = RuntimeError("OPENROUTER_API_KEY or OPENROUTER_VISION_MODELS not configured.")

    if allow_gemini_fallback:
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        if gemini_key:
            try:
                print(f"[INFO] Falling back to Gemini Vision OCR ({gemini_model})...")
                text = _call_vision_endpoint(
                    url=GEMINI_OPENAI_CHAT_URL,
                    api_key=gemini_key,
                    model_id=gemini_model,
                    image_url=image_url,
                    timeout=timeout,
                )
                if text:
                    return text
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="ignore")[:240]
                print(f"[WARNING] Gemini Vision OCR fallback failed (HTTP {exc.code}): {detail}")
                last_error = exc
            except Exception as exc:
                print(f"[WARNING] Gemini Vision OCR fallback failed: {exc}")
                last_error = exc

    raise RuntimeError(f"All Vision OCR providers failed. Last error: {last_error}")


def extract_pdf_text(
    path: str,
    use_cache: bool = True,
    max_pages: Optional[int] = None,
    min_text_chars: Optional[int] = None,
    dpi: Optional[int] = None,
) -> str:
    """Extract text from a PDF: uses embedded text layer first, falls back to OpenRouter Vision OCR for scanned pages."""
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    cache_file = _ocr_cache_path(pdf_path) if use_cache else None
    if cache_file is not None and cache_file.is_file():
        cached = cache_file.read_text(encoding="utf-8", errors="ignore").strip()
        if cached:
            print(f"[INFO] Loaded cached PDF text for {pdf_path.name} ({len(cached)} chars).")
            return cached

    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'pymupdf' (fitz). Run: pip install pymupdf") from exc

    page_limit = (
        int(max_pages)
        if max_pages is not None
        else int(os.getenv("PDF_OCR_MAX_PAGES", str(PDF_OCR_MAX_PAGES)))
    )
    text_threshold = (
        int(min_text_chars)
        if min_text_chars is not None
        else int(os.getenv("PDF_MIN_TEXT_CHARS", str(PDF_MIN_TEXT_CHARS)))
    )
    render_dpi = int(dpi) if dpi is not None else int(os.getenv("PDF_OCR_DPI", str(PDF_OCR_DPI)))

    extracted_pages: List[str] = []
    ocr_count = 0
    text_count = 0

    with fitz.open(str(pdf_path)) as doc:
        total_pages = len(doc)
        pages_to_process = min(total_pages, page_limit) if page_limit > 0 else total_pages
        if total_pages > pages_to_process:
            print(
                f"[WARNING] PDF '{pdf_path.name}' has {total_pages} pages; "
                f"processing first {pages_to_process} pages (PDF_OCR_MAX_PAGES={page_limit})."
            )

        for idx in range(pages_to_process):
            page = doc[idx]
            embedded = (page.get_text("text") or "").strip()
            if len(embedded) >= text_threshold:
                extracted_pages.append(embedded)
                text_count += 1
                continue

            print(f"[PROCESS] OCR page {idx + 1}/{pages_to_process} of '{pdf_path.name}' via OpenRouter Vision...")
            pix = page.get_pixmap(dpi=render_dpi, alpha=False)
            png_bytes = pix.tobytes("png")
            try:
                ocr_text = ocr_image_bytes_with_openrouter(png_bytes)
                if ocr_text:
                    extracted_pages.append(ocr_text)
                    ocr_count += 1
            except Exception as exc:
                print(f"[WARNING] Skipping page {idx + 1} OCR due to error: {exc}")
                if embedded:
                    extracted_pages.append(embedded)

    full_text = "\n\n".join(part.strip() for part in extracted_pages if part and part.strip()).strip()
    print(
        f"[INFO] PDF '{pdf_path.name}' extracted: {text_count} text page(s), "
        f"{ocr_count} OCR page(s), {len(full_text)} chars."
    )

    if cache_file is not None and full_text:
        try:
            cache_file.write_text(full_text, encoding="utf-8")
        except Exception as exc:
            print(f"[WARNING] Could not write OCR cache {cache_file}: {exc}")

    return full_text
