"""Opt-in Observability & Tracing for TMed-QA (LangFuse & LangSmith).

Zero overhead when unconfigured. Supports:
- LangFuse (open-source, Cloud or self-hosted Docker): activated when LANGFUSE_PUBLIC_KEY
  and LANGFUSE_SECRET_KEY are set (unless LANGFUSE_ENABLED=false). Compatible with both
  LangFuse SDK v3 (`langfuse.langchain.CallbackHandler`) and v2 (`langfuse.callback.CallbackHandler`).
- LangSmith (native LangChain/LangGraph tracing): activated when LANGSMITH_TRACING=true
  or LANGCHAIN_TRACING_V2=true together with LANGSMITH_API_KEY / LANGCHAIN_API_KEY.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

_MISSING_LANGFUSE_WARNED = False


def _flag_enabled(name: str, default: Optional[bool] = None) -> Optional[bool]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _sync_langsmith_env() -> bool:
    """Mirror LANGSMITH_* variables to LANGCHAIN_* so LangGraph's native tracer activates cleanly."""
    explicit_flag = _flag_enabled("LANGSMITH_TRACING")
    legacy_flag = _flag_enabled("LANGCHAIN_TRACING_V2")
    api_key = (os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY") or "").strip()

    enabled = bool(api_key and (explicit_flag is True or legacy_flag is True))
    if not enabled:
        return False

    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_API_KEY", api_key)
    project = (os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "TMed-QA").strip()
    os.environ.setdefault("LANGCHAIN_PROJECT", project)
    endpoint = (os.getenv("LANGSMITH_ENDPOINT") or os.getenv("LANGCHAIN_ENDPOINT") or "").strip()
    if endpoint:
        os.environ.setdefault("LANGCHAIN_ENDPOINT", endpoint)
    return True


def _is_langfuse_configured() -> bool:
    explicit = _flag_enabled("LANGFUSE_ENABLED")
    if explicit is False:
        return False
    pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    return bool(pub and sec)


def _build_langfuse_handler(
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    trace_name: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[Any]:
    global _MISSING_LANGFUSE_WARNED
    if not _is_langfuse_configured():
        return None

    pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    host = (os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com").strip()

    # Try LangFuse SDK v3 first (`langfuse.langchain.CallbackHandler`), then v2 (`langfuse.callback.CallbackHandler`).
    handler_cls = None
    is_v3 = False
    try:
        from langfuse.langchain import CallbackHandler as V3Handler  # type: ignore

        handler_cls = V3Handler
        is_v3 = True
    except ImportError:
        try:
            from langfuse.callback import CallbackHandler as V2Handler  # type: ignore

            handler_cls = V2Handler
            is_v3 = False
        except ImportError:
            if not _MISSING_LANGFUSE_WARNED:
                _MISSING_LANGFUSE_WARNED = True
                print(
                    "[WARNING] LangFuse keys detected but 'langfuse' package is not installed. "
                    "Install with: pip install langfuse"
                )
            return None

    try:
        if is_v3:
            # SDK v3 reads LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST from env
            # and accepts session/user/tags via LangChain config metadata (`langfuse_*`).
            os.environ.setdefault("LANGFUSE_HOST", host)
            return handler_cls()
        return handler_cls(
            public_key=pub,
            secret_key=sec,
            host=host,
            session_id=session_id,
            user_id=user_id,
            trace_name=trace_name,
            tags=list(tags) if tags else None,
            metadata=dict(metadata) if metadata else None,
        )
    except Exception as exc:
        print(f"[WARNING] Failed to initialize LangFuse CallbackHandler: {exc}")
        return None


def get_tracing_status() -> Dict[str, Any]:
    """Return active observability backends for health/info endpoints."""
    backends: List[str] = []
    lf_enabled = _is_langfuse_configured()
    ls_enabled = _sync_langsmith_env()

    if lf_enabled:
        backends.append("langfuse")
    if ls_enabled:
        backends.append("langsmith")

    return {
        "enabled": bool(backends),
        "backends": backends,
        "summary": "+".join(backends) if backends else "disabled",
        "langfuse_host": (os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com").strip()
        if lf_enabled
        else None,
        "langsmith_project": (os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "TMed-QA").strip()
        if ls_enabled
        else None,
    }


def build_trace_config(
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    trace_name: str = "tmed_qa_chat",
    tags: Optional[Sequence[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a LangGraph/LangChain RunnableConfig with opt-in LangFuse & LangSmith metadata."""
    _sync_langsmith_env()

    tag_list = list(dict.fromkeys([t for t in (tags or ["tmed-qa"]) if t]))
    meta: Dict[str, Any] = dict(metadata or {})
    if session_id:
        meta["session_id"] = session_id
        meta["langfuse_session_id"] = session_id
    if user_id:
        meta["user_id"] = user_id
        meta["langfuse_user_id"] = user_id
    if tag_list:
        meta["langfuse_tags"] = tag_list

    config: Dict[str, Any] = {
        "run_name": trace_name,
        "tags": tag_list,
        "metadata": meta,
    }

    lf_handler = _build_langfuse_handler(
        session_id=session_id,
        user_id=user_id,
        trace_name=trace_name,
        tags=tag_list,
        metadata=meta,
    )
    if lf_handler is not None:
        config["callbacks"] = [lf_handler]

    return config


def flush_traces(config: Optional[Dict[str, Any]] = None) -> None:
    """Flush buffered LangFuse trace events (especially before CLI/eval script exit)."""
    callbacks = (config or {}).get("callbacks") or []
    for cb in callbacks:
        flush_fn = getattr(cb, "flush", None)
        if callable(flush_fn):
            try:
                flush_fn()
            except Exception:
                pass
    if _is_langfuse_configured():
        try:
            from langfuse import get_client  # type: ignore

            client = get_client()
            if client is not None and hasattr(client, "flush"):
                client.flush()
        except Exception:
            pass
