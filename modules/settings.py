# config.py
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _data_file(pattern: str) -> str:
    for search_dir in (DATA_DIR / "ocr", DATA_DIR):
        if search_dir.exists():
            matches = sorted(search_dir.glob(pattern))
            if matches:
                return str(matches[0])
    return str(DATA_DIR / "ocr" / pattern.replace("*", ""))


_load_dotenv(BASE_DIR / ".env")

# --- MODEL CONFIG ---
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "keepitreal/vietnamese-sbert")
RERANKER_BACKEND = os.getenv("RERANKER_BACKEND", "auto").strip().lower()  # api | local | auto
RERANKER_API_CHAIN = [
    p.strip().lower()
    for p in os.getenv("RERANKER_API_CHAIN", "jina,cohere,voyage").split(",")
    if p.strip()
]
RERANKER_API_TIMEOUT_SECONDS = float(os.getenv("RERANKER_API_TIMEOUT_SECONDS", "15"))
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL_NAME", "AITeamVN/Vietnamese_Reranker")
RERANKER_MAX_LENGTH = int(os.getenv("RERANKER_MAX_LENGTH", "384"))
VECTOR_STORE_BACKEND = os.getenv("VECTOR_STORE_BACKEND", "auto").strip().lower()

# API-backed LLM config. Values default to the provider chain declared in .env.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
LLM_PROVIDER_CHAIN = [
    provider.strip().lower()
    for provider in os.getenv("LLM_PROVIDER_CHAIN", LLM_PROVIDER).split(",")
    if provider.strip()
]
LLM_FALLBACK_PROVIDER = os.getenv("LLM_FALLBACK_PROVIDER", "").strip().lower()
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "").strip()

LLM_API_PROVIDERS = {
    "openrouter": {
        "api_key_env": "OPENROUTER_API_KEY",
        "model_env": "OPENROUTER_MODEL",
        "base_url": "https://openrouter.ai/api/v1",
    },
    "mistral": {
        "api_key_env": "MISTRAL_API_KEY",
        "model_env": "MISTRAL_MODEL",
        "base_url": "https://api.mistral.ai/v1",
    },
    "cerebras": {
        "api_key_env": "CEREBRAS_API_KEY",
        "model_env": "CEREBRAS_MODEL",
        "base_url": "https://api.cerebras.ai/v1",
    },
    "groq": {
        "api_key_env": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
        "base_url": "https://api.groq.com/openai/v1",
    },
    "openai": {
        "api_key_env": "OPENAI_API_KEY",
        "model_env": "OPENAI_MODEL",
        "base_url": None,
    },
    "gemini": {
        "api_key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
    },
}

# --- PATHS ---
DATA_DIR = BASE_DIR / "Data"
EMBEDDING_ARTIFACTS_DIR = Path(os.getenv("EMBEDDING_ARTIFACTS_DIR", str(DATA_DIR / "embedding")))
EMBEDDING_RUN_DIR = os.getenv("EMBEDDING_RUN_DIR", "").strip()
CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", str(BASE_DIR / "database"))
USER_SOURCES_DIR = Path(os.getenv("USER_SOURCES_DIR", str(BASE_DIR / "user_sources")))

FILES = {
    "noi_khoa_gs_chau": _data_file("2010. Noi Khoa YHCT - GS Hoang Bao Chau. NXB Thoi Dai.docx"),
    "benh_ngu_quan": _data_file("*quan.docx"),
    "nhi_khoa": _data_file("nhi-khoa-y-hoc-co-truyen.docx"),
    "noi_khoa_general": _data_file("noi-khoa-y-hoc-co-truyen.docx"),
    "eval_json": _data_file("*quan.json"),
    "predictions": str(BASE_DIR / "crag_predictions.txt"),
}

# --- PARAMETERS ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))
RERANK_CANDIDATE_K = int(os.getenv("RERANK_CANDIDATE_K", "10"))
RRF_CANDIDATE_K = int(os.getenv("RRF_CANDIDATE_K", "30"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.3"))
RERANKER_SCORE_THRESHOLD = float(os.getenv("RERANKER_SCORE_THRESHOLD", "0.25"))
HYBRID_SCORE_THRESHOLD = RERANKER_SCORE_THRESHOLD

# --- PDF OCR (OpenRouter Vision) ---
OPENROUTER_VISION_MODELS = [
    m.strip()
    for m in os.getenv(
        "OPENROUTER_VISION_MODELS",
        "google/gemma-4-31b-it:free,google/gemma-4-26b-a4b-it:free,nvidia/nemotron-3.5-super-vl:free,openrouter/free",
    ).split(",")
    if m.strip()
]
PDF_OCR_DPI = int(os.getenv("PDF_OCR_DPI", "150"))
PDF_MIN_TEXT_CHARS = int(os.getenv("PDF_MIN_TEXT_CHARS", "80"))
PDF_OCR_MAX_PAGES = int(os.getenv("PDF_OCR_MAX_PAGES", "25"))

# --- CONVERSATIONAL MEMORY (Redis Hot + SQLite Cold) ---
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0").strip()
REDIS_MEMORY_TTL = int(os.getenv("REDIS_MEMORY_TTL", "86400"))
MEMORY_DB_PATH = Path(os.getenv("MEMORY_DB_PATH", str(BASE_DIR / "memory.sqlite3")))
MEMORY_WINDOW_TURNS = int(os.getenv("MEMORY_WINDOW_TURNS", "4"))