"""Pluggable Multi-Provider Reranker API Client (Jina AI, Cohere, Voyage AI).

Uses Python standard library HTTP (`urllib.request`) — zero extra dependencies.
Features:
- Automatic failover chain (default: jina -> cohere -> voyage)
- Process-wide thread-safe Circuit Breaker / Cooldown on HTTP 429, 401/403, and 5xx
- Parallel multi-sub-query scoring via ThreadPoolExecutor (respecting free-tier concurrency)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

RERANKER_PROVIDERS: Dict[str, Dict[str, str]] = {
    "jina": {
        "url": "https://api.jina.ai/v1/rerank",
        "api_key_env": "JINA_API_KEY",
        "model_env": "JINA_RERANKER_MODEL",
        "default_model": "jina-reranker-v3",
    },
    "cohere": {
        "url": "https://api.cohere.com/v2/rerank",
        "api_key_env": "COHERE_API_KEY",
        "model_env": "COHERE_RERANKER_MODEL",
        "default_model": "rerank-v3.5",
    },
    "voyage": {
        "url": "https://api.voyageai.com/v1/rerank",
        "api_key_env": "VOYAGE_API_KEY",
        "model_env": "VOYAGE_RERANKER_MODEL",
        "default_model": "rerank-2.5",
    },
}

_COOLDOWN_LOCK = threading.Lock()
_RERANKER_COOLDOWNS: Dict[str, float] = {}
_LAST_RERANKER_STATE = threading.local()


def reset_reranker_cooldowns() -> None:
    with _COOLDOWN_LOCK:
        _RERANKER_COOLDOWNS.clear()


def get_reranker_cooldowns() -> Dict[str, float]:
    now = time.monotonic()
    with _COOLDOWN_LOCK:
        return {k: round(v - now, 2) for k, v in _RERANKER_COOLDOWNS.items() if v > now}


def get_last_used_reranker() -> Optional[str]:
    return getattr(_LAST_RERANKER_STATE, "provider", None)


def _record_last_used_reranker(provider_key: str) -> None:
    _LAST_RERANKER_STATE.provider = provider_key


def _set_cooldown(key: str, seconds: float) -> None:
    if seconds <= 0:
        return
    with _COOLDOWN_LOCK:
        _RERANKER_COOLDOWNS[key] = time.monotonic() + seconds


def _clear_cooldown(key: str) -> None:
    with _COOLDOWN_LOCK:
        _RERANKER_COOLDOWNS.pop(key, None)


def _classify_http_error(exc: Exception) -> Tuple[str, float]:
    if isinstance(exc, urllib.error.HTTPError):
        code = int(exc.code)
        if code == 429:
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if retry_after:
                try:
                    return "429", min(max(float(retry_after), 5.0), 900.0)
                except ValueError:
                    pass
            return "429", float(os.getenv("RERANKER_429_COOLDOWN_SECONDS", "60"))
        if code in {401, 402, 403, 404}:
            return f"http-{code}", 900.0
        if code >= 500:
            return f"http-{code}", 20.0
        return f"http-{code}", 30.0
    return type(exc).__name__, 20.0


def configured_api_reranker_specs(chain: Optional[Sequence[str]] = None) -> List[Tuple[str, str, str, str]]:
    """Return list of (provider, model, url, api_key) for configured API rerankers."""
    if chain is None:
        raw = os.getenv("RERANKER_API_CHAIN", "jina,cohere,voyage")
        providers = [p.strip().lower() for p in raw.split(",") if p.strip()]
    else:
        providers = [p.strip().lower() for p in chain if p.strip()]

    specs: List[Tuple[str, str, str, str]] = []
    seen = set()
    for prov in providers:
        if prov in seen or prov not in RERANKER_PROVIDERS:
            continue
        seen.add(prov)
        cfg = RERANKER_PROVIDERS[prov]
        api_key = os.getenv(cfg["api_key_env"], "").strip()
        if not api_key:
            continue
        model = os.getenv(cfg["model_env"], cfg["default_model"]).strip() or cfg["default_model"]
        specs.append((prov, model, cfg["url"], api_key))
    return specs


class APIReranker:
    """Multi-provider HTTP Reranker with automatic failover and circuit breaker."""

    def __init__(
        self,
        specs: Sequence[Tuple[str, str, str, str]],
        timeout_seconds: Optional[float] = None,
        max_workers: int = 2,
    ):
        self.specs = list(specs)
        self.timeout_seconds = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(os.getenv("RERANKER_API_TIMEOUT_SECONDS", "15"))
        )
        self.max_workers = max(1, int(max_workers))

    @property
    def summary(self) -> str:
        return ", ".join(f"{p}:{m}" for p, m, _, _ in self.specs)

    def _call_provider(
        self,
        provider: str,
        model: str,
        url: str,
        api_key: str,
        query: str,
        documents: Sequence[str],
    ) -> List[float]:
        payload: Dict[str, Any] = {
            "model": model,
            "query": query,
            "documents": list(documents),
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        items = body.get("results") or body.get("data") or []
        scores = [0.0] * len(documents)
        seen_indices = 0
        for item in items:
            idx = item.get("index")
            if idx is None or not (0 <= int(idx) < len(documents)):
                continue
            scores[int(idx)] = float(item.get("relevance_score", 0.0))
            seen_indices += 1

        if seen_indices == 0 and documents:
            raise ValueError(f"Empty rerank results from {provider}:{model}")
        return scores

    def score_documents(self, query: str, documents: Sequence[str]) -> Optional[Tuple[List[float], str]]:
        """Score `documents` against `query` using the first healthy API reranker."""
        doc_texts = list(documents or [])
        if not doc_texts:
            return [], "none"

        now = time.monotonic()
        healthy: List[Tuple[str, str, str, str]] = []
        cooled: List[Tuple[str, str, str, str, float]] = []
        with _COOLDOWN_LOCK:
            for spec in self.specs:
                key = f"{spec[0]}:{spec[1]}"
                until = _RERANKER_COOLDOWNS.get(key, 0.0)
                if until > now:
                    cooled.append((*spec, until - now))
                else:
                    healthy.append(spec)

        ordered = healthy + [(p, m, u, k) for p, m, u, k, _ in sorted(cooled, key=lambda x: x[4])]
        for idx, (prov, model, url, api_key) in enumerate(ordered):
            key = f"{prov}:{model}"
            try:
                raw_scores = self._call_provider(prov, model, url, api_key, query, doc_texts)
                _clear_cooldown(key)
                _record_last_used_reranker(key)
                return raw_scores, key
            except Exception as exc:
                kind, cd = _classify_http_error(exc)
                _set_cooldown(key, cd)
                if idx < len(ordered) - 1:
                    nxt = f"{ordered[idx + 1][0]}:{ordered[idx + 1][1]}"
                    print(f"[RERANK-API] {key} failed ({kind}, cooldown {int(cd)}s) -> switching to {nxt}")
                else:
                    print(f"[RERANK-API] {key} failed ({kind}, cooldown {int(cd)}s)")
        return None

    def score_groups(
        self,
        groups: Sequence[Tuple[str, Sequence[str]]],
    ) -> Optional[List[Tuple[List[float], str]]]:
        """Score multiple (sub_query, doc_texts) groups concurrently with bounded concurrency."""
        if not groups:
            return []
        if len(groups) == 1:
            res = self.score_documents(groups[0][0], groups[0][1])
            return [res] if res is not None else None

        workers = min(self.max_workers, len(groups))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda item: self.score_documents(item[0], item[1]), groups))
        if any(r is None for r in results):
            return None
        return [r for r in results if r is not None]
