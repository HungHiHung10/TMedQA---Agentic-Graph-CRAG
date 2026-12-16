# utils.py
import hashlib
import math
import os
import random
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.runnables import Runnable

from modules.settings import (
    EMBEDDING_MODEL_NAME,
    LLM_API_PROVIDERS,
    LLM_FALLBACK_MODEL,
    LLM_FALLBACK_PROVIDER,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_PROVIDER_CHAIN,
)

# Process-wide circuit breaker cooldown state shared across Planner, Contextualizer, Generator & Judge.
_COOLDOWN_LOCK = threading.Lock()
_PROVIDER_COOLDOWNS: Dict[str, float] = {}
_LAST_USED_STATE = threading.local()


def reset_provider_cooldowns() -> None:
    """Clear all recorded provider cooldown timers (useful in tests or manual recovery)."""
    with _COOLDOWN_LOCK:
        _PROVIDER_COOLDOWNS.clear()


def get_provider_cooldowns() -> Dict[str, float]:
    """Return remaining cooldown seconds for currently cooled-down providers."""
    now = time.monotonic()
    with _COOLDOWN_LOCK:
        return {
            key: round(until - now, 2)
            for key, until in _PROVIDER_COOLDOWNS.items()
            if until > now
        }


def get_last_used_provider(purpose: Optional[str] = None) -> Optional[str]:
    """Return the last provider:model key that successfully served a call on this thread."""
    by_purpose = getattr(_LAST_USED_STATE, "by_purpose", None) or {}
    if purpose:
        return by_purpose.get(purpose)
    return getattr(_LAST_USED_STATE, "latest", None)


def _record_last_used_provider(purpose: str, provider_key: str) -> None:
    by_purpose = getattr(_LAST_USED_STATE, "by_purpose", None)
    if by_purpose is None:
        by_purpose = {}
        _LAST_USED_STATE.by_purpose = by_purpose
    by_purpose[purpose] = provider_key
    _LAST_USED_STATE.latest = provider_key


def _extract_retry_after_seconds(exc: Exception) -> Optional[float]:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is not None:
            try:
                val = float(str(raw).strip())
                if val > 0:
                    return min(max(val, 5.0), 1800.0)
            except ValueError:
                pass
    msg = str(exc or "")
    match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds|m|min|minutes)", msg, flags=re.I)
    if match:
        val = float(match.group(1))
        unit = match.group(2).lower()
        if unit == "ms":
            val /= 1000.0
        elif unit.startswith("m"):
            val *= 60.0
        return min(max(val, 5.0), 1800.0)
    return None


def _classify_llm_error(exc: Exception) -> Tuple[str, float, bool]:
    """Classify an LLM API exception into (kind, cooldown_seconds, retryable_on_last_resort)."""
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None) if resp is not None else None
    msg = str(exc or "")
    msg_low = msg.lower()
    exc_name = type(exc).__name__.lower()

    if status is None:
        m = re.search(r"\b(400|401|403|404|429|500|502|503|504)\b", msg)
        if m:
            status = int(m.group(1))

    retry_after = _extract_retry_after_seconds(exc)

    # 1. Rate Limit / Quota (HTTP 429)
    if status == 429 or "ratelimit" in exc_name or "rate limit" in msg_low or "too many requests" in msg_low or "resource_exhausted" in msg_low:
        is_daily = any(
            marker in msg_low
            for marker in ("per day", "tokens per day", "requests per day", "daily", " tpd", " rpd", "quota exceeded")
        )
        if is_daily:
            default_cd = float(os.getenv("LLM_DAILY_COOLDOWN_SECONDS", "600"))
            return "429-daily", (retry_after if retry_after is not None else default_cd), False
        default_cd = float(os.getenv("LLM_RATE_LIMIT_COOLDOWN_SECONDS", "60"))
        return "429-rpm", (retry_after if retry_after is not None else default_cd), True

    # 2. Permanent client/auth/model errors (never retry)
    if status in {400, 401, 403, 404} or "authentication" in exc_name or "notfound" in exc_name:
        default_cd = float(os.getenv("LLM_PERM_ERROR_COOLDOWN_SECONDS", "900"))
        return f"http-{status or 'auth'}", default_cd, False

    # 3. Transient server / timeout / network errors
    if (
        status in {500, 502, 503, 504}
        or "timeout" in exc_name
        or "timeout" in msg_low
        or "connection" in exc_name
        or "overloaded" in msg_low
    ):
        return f"transient-{status or 'net'}", 20.0, True

    return f"error-{type(exc).__name__}", 15.0, True


class ResilientFallbackLLM(Runnable):
    """Circuit-breaker + cooldown + last-resort exponential backoff wrapper for LangChain chat models."""

    def __init__(
        self,
        candidates: Sequence[Tuple[str, Any]],
        purpose: str = "generation",
        max_last_resort_retries: Optional[int] = None,
        backoff_base_seconds: Optional[float] = None,
    ):
        self.candidates: List[Tuple[str, Any]] = list(candidates)
        self.purpose = purpose
        self.max_last_resort_retries = (
            int(max_last_resort_retries)
            if max_last_resort_retries is not None
            else int(os.getenv("LLM_LAST_RESORT_RETRIES", "2"))
        )
        self.backoff_base_seconds = (
            float(backoff_base_seconds)
            if backoff_base_seconds is not None
            else float(os.getenv("LLM_BACKOFF_BASE_SECONDS", "1.5"))
        )

    @staticmethod
    def _is_cooled_down(key: str, now: float) -> bool:
        with _COOLDOWN_LOCK:
            return now < _PROVIDER_COOLDOWNS.get(key, 0.0)

    @staticmethod
    def _set_cooldown(key: str, seconds: float) -> None:
        if seconds <= 0:
            return
        with _COOLDOWN_LOCK:
            _PROVIDER_COOLDOWNS[key] = time.monotonic() + seconds

    @staticmethod
    def _clear_cooldown(key: str) -> None:
        with _COOLDOWN_LOCK:
            _PROVIDER_COOLDOWNS.pop(key, None)

    @staticmethod
    def _is_empty_response(result: Any) -> bool:
        if result is None:
            return True
        if isinstance(result, str):
            return not result.strip()
        if hasattr(result, "content"):
            content = getattr(result, "content", "")
            if isinstance(content, str):
                return not content.strip()
        return False

    def invoke(self, input: Any, config: Optional[dict] = None, **kwargs: Any) -> Any:
        now = time.monotonic()
        healthy: List[Tuple[str, Any]] = []
        cooled: List[Tuple[str, Any, float]] = []

        with _COOLDOWN_LOCK:
            for key, model in self.candidates:
                until = _PROVIDER_COOLDOWNS.get(key, 0.0)
                if until > now:
                    cooled.append((key, model, until - now))
                else:
                    healthy.append((key, model))

        last_exc: Optional[Exception] = None
        last_retryable_candidate: Optional[Tuple[str, Any]] = None
        empty_fallback_result: Any = None
        empty_fallback_key: Optional[str] = None

        # Pass 1: Try all healthy (non-cooled) providers with instant failover.
        for idx, (key, model) in enumerate(healthy):
            has_more = idx < len(healthy) - 1
            try:
                result = model.invoke(input, config=config)
                if self._is_empty_response(result):
                    empty_fallback_result = result
                    empty_fallback_key = key
                    if has_more:
                        print(f"[LLM] {key} returned empty content ({self.purpose}) -> failing over")
                        continue
                self._clear_cooldown(key)
                _record_last_used_provider(self.purpose, key)
                return result
            except Exception as exc:
                last_exc = exc
                kind, cooldown_sec, retryable = _classify_llm_error(exc)
                self._set_cooldown(key, cooldown_sec)
                if retryable:
                    last_retryable_candidate = (key, model)
                if has_more:
                    next_key = healthy[idx + 1][0]
                    print(f"[LLM] {key} failed ({kind}, cooldown {int(cooldown_sec)}s) -> switching to {next_key}")
                else:
                    print(f"[LLM] {key} failed ({kind}, cooldown {int(cooldown_sec)}s)")

        if empty_fallback_result is not None and last_exc is None:
            if empty_fallback_key:
                _record_last_used_provider(self.purpose, empty_fallback_key)
            return empty_fallback_result

        # Pass 2: Last-resort exponential backoff + jitter (either on the final retryable provider,
        # or on the cooled provider with shortest remaining wait if all were already in cooldown).
        retry_target = last_retryable_candidate
        if retry_target is None and cooled:
            cooled.sort(key=lambda item: item[2])
            retry_target = (cooled[0][0], cooled[0][1])

        if retry_target is not None and self.max_last_resort_retries > 0:
            key, model = retry_target
            for attempt in range(self.max_last_resort_retries):
                delay = self.backoff_base_seconds * (2 ** attempt) + random.uniform(0.0, 0.5)
                print(f"[LLM] Last-resort backoff {delay:.1f}s before retrying {key} ({attempt + 1}/{self.max_last_resort_retries})...")
                time.sleep(delay)
                try:
                    result = model.invoke(input, config=config)
                    if not self._is_empty_response(result):
                        self._clear_cooldown(key)
                        _record_last_used_provider(self.purpose, key)
                        return result
                    empty_fallback_result = result
                except Exception as exc:
                    last_exc = exc
                    kind, cooldown_sec, retryable = _classify_llm_error(exc)
                    self._set_cooldown(key, cooldown_sec)
                    if not retryable:
                        break

        if empty_fallback_result is not None:
            return empty_fallback_result
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"All LLM providers unavailable for purpose='{self.purpose}'.")


class HashingEmbeddingBackend:
    """Small offline fallback embedding model for demos when HuggingFace is unavailable."""

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"\w+", (text or "").lower(), flags=re.UNICODE)
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8", errors="ignore")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def load_embeddings():
    if os.getenv("EMBEDDING_BACKEND", "huggingface").strip().lower() == "hashing":
        print("[INIT] Using offline hashing embeddings.")
        return HashingEmbeddingBackend()

    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:
        print(f"[WARNING] HuggingFace embeddings unavailable: {exc}")
        print("[INIT] Falling back to offline hashing embeddings.")
        return HashingEmbeddingBackend()

    print(f"[INIT] Loading Embedding Model: {EMBEDDING_MODEL_NAME}...")
    try:
        model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            # model_kwargs={'device': 'cuda'},
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        model.embed_query("health check")
        return model
    except Exception as exc:
        print(f"[WARNING] HuggingFace embeddings failed: {exc}")
        print("[INIT] Falling back to offline hashing embeddings.")
        return HashingEmbeddingBackend()


def _providers() -> List[str]:
    providers = [LLM_PROVIDER] + LLM_PROVIDER_CHAIN
    if LLM_FALLBACK_PROVIDER:
        providers.append(LLM_FALLBACK_PROVIDER)

    chain = []
    for provider in providers:
        provider = provider.strip().lower()
        if provider and provider not in chain:
            chain.append(provider)
    return chain


def _model_name(provider: str) -> str:
    if provider not in LLM_API_PROVIDERS:
        raise ValueError(f"Unsupported LLM provider '{provider}'.")

    provider_cfg = LLM_API_PROVIDERS[provider]
    provider_model = os.getenv(provider_cfg["model_env"], "").strip()
    if provider_model:
        return provider_model

    if provider == LLM_PROVIDER and LLM_MODEL:
        return LLM_MODEL
    if provider == LLM_FALLBACK_PROVIDER and LLM_FALLBACK_MODEL:
        return LLM_FALLBACK_MODEL

    raise ValueError(
        f"Missing model config for LLM provider '{provider}'. "
        f"Set {provider_cfg['model_env']} in .env."
    )
def _chat_model(provider: str, max_tokens: int, model_override: str = None, has_fallback: bool = False):
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'langchain-openai'. Run: pip install -r requirements.txt") from exc

    if provider not in LLM_API_PROVIDERS:
        raise ValueError(f"Unsupported LLM provider '{provider}'.")

    provider_cfg = LLM_API_PROVIDERS[provider]
    api_key = os.getenv(provider_cfg["api_key_env"], "").strip()
    if not api_key:
        print(f"[WARNING] Skip provider '{provider}' because {provider_cfg['api_key_env']} is not set.")
        return None

    model_to_use = model_override or _model_name(provider)
    # ResilientFallbackLLM handles circuit-breaker cooldowns and last-resort exponential backoff,
    # so keep SDK-level retries at 0 when managed by the resilient chain (prevents double-waiting).
    if has_fallback:
        retries = int(os.getenv("LLM_FALLBACK_CHAIN_RETRIES", "0"))
    else:
        retries = 0
    kwargs = {
        "model": model_to_use,
        "api_key": api_key,
        "temperature": 0,
        "max_tokens": max_tokens,
        "timeout": float(os.getenv("LLM_TIMEOUT_SECONDS", "25")),
        "max_retries": retries,
    }

    if provider_cfg["base_url"]:
        kwargs["base_url"] = provider_cfg["base_url"]

    # Prevent reasoning models (e.g. openai/gpt-oss-120b on Groq) from burning all max_tokens
    # on hidden chain-of-thought and returning an empty content string for JSON planner/judge tasks.
    if provider == "groq" and "gpt-oss" in model_to_use.lower():
        kwargs["extra_body"] = {"reasoning_effort": "low"}

    if provider == "openrouter":
        kwargs["default_headers"] = {
            "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "http://localhost"),
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "Agentic-CRAG"),
        }

    return ChatOpenAI(**kwargs)


def _api_llm(max_tokens: int, purpose: str, preferred_provider: Optional[str] = None):
    providers = _providers()
    if preferred_provider:
        pref = preferred_provider.strip().lower()
        if pref in LLM_API_PROVIDERS:
            providers = [pref] + [p for p in providers if p != pref]

    primary_specs: List[Tuple[str, str, str]] = []
    secondary_specs: List[Tuple[str, str, str]] = []
    for provider in providers:
        try:
            model_name = _model_name(provider)
            primary_specs.append((provider, provider, model_name))

            # Queue provider-specific fallback model (e.g. GROQ_FALLBACK_MODEL) AFTER
            # all primary providers in LLM_PROVIDER_CHAIN (e.g. groq -> gemini -> groq-fallback).
            fallback_var = f"{provider.upper()}_FALLBACK_MODEL"
            fallback_model = os.getenv(fallback_var, "").strip()
            if fallback_model and fallback_model != model_name:
                secondary_specs.append((provider, f"{provider}-fallback", fallback_model))
        except Exception as exc:
            print(f"[WARNING] Skip provider '{provider}': {exc}")
            continue

    configured_specs = primary_specs + secondary_specs

    configured_models: List[Tuple[str, str, object]] = []
    for idx, (provider, label, model_name) in enumerate(configured_specs):
        has_fallback = idx < len(configured_specs) - 1
        try:
            model = _chat_model(
                provider,
                max_tokens=max_tokens,
                model_override=model_name,
                has_fallback=has_fallback,
            )
            if model is not None:
                configured_models.append((label, model_name, model))
        except Exception as exc:
            print(f"[WARNING] Skip provider '{label}': {exc}")
            continue

    if not configured_models:
        providers_str = ", ".join(providers) or "<empty>"
        raise RuntimeError(f"No usable API LLM providers configured. Checked: {providers_str}")

    provider_summary = ", ".join(f"{provider}:{model}" for provider, model, _ in configured_models)
    print(f"[INIT] Using API {purpose} LLM provider chain: {provider_summary}")

    candidates = [(f"{label}:{model_name}", model) for label, model_name, model in configured_models]
    return ResilientFallbackLLM(candidates=candidates, purpose=purpose)


def load_llm():
    return _api_llm(max_tokens=2048, purpose="generation")


def load_planner_llm():
    planner_model = os.getenv("PLANNER_MODEL", "").strip()
    if planner_model:
        model = _chat_model(LLM_PROVIDER, max_tokens=1024, model_override=planner_model)
        if model is not None:
            print(f"[INIT] Using dedicated Planner LLM: {LLM_PROVIDER}:{planner_model}")
            return ResilientFallbackLLM(
                candidates=[(f"{LLM_PROVIDER}:{planner_model}", model)],
                purpose="planner",
            )
    return _api_llm(max_tokens=1024, purpose="planner")


def load_judge():
    judge_provider = os.getenv("JUDGE_PROVIDER", "").strip().lower() or None
    return _api_llm(max_tokens=1024, purpose="judge", preferred_provider=judge_provider)
# Backward-compatible names for older imports.
HashingEmbeddings = HashingEmbeddingBackend
load_embedding_backend = load_embeddings
load_embedding_model = load_embeddings
load_generation_model = load_llm
load_llm_model = load_llm
load_evaluation_model = load_judge
load_judge_model = load_judge