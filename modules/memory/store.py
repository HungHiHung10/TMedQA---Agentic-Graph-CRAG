import json
import os
import sqlite3
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from modules.settings import (
    MEMORY_DB_PATH,
    MEMORY_WINDOW_TURNS,
    REDIS_MEMORY_TTL,
    REDIS_URL,
)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class MemoryStore:
    """Two-tier conversational memory:
    - Hot Layer: Redis (fast session window + summary with TTL, optional / auto-fallback)
    - Cold Layer: SQLite (durable chat_sessions, chat_messages, and query_telemetry)
    """

    def __init__(
        self,
        db_path: Optional[Path] = None,
        redis_url: Optional[str] = None,
        redis_ttl: Optional[int] = None,
        window_turns: Optional[int] = None,
        redis_client: Any = None,
    ):
        self.db_path = Path(db_path) if db_path is not None else Path(
            os.getenv("MEMORY_DB_PATH", str(MEMORY_DB_PATH))
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.redis_url = (
            redis_url if redis_url is not None else os.getenv("REDIS_URL", REDIS_URL)
        ).strip()
        self.redis_ttl = (
            int(redis_ttl)
            if redis_ttl is not None
            else int(os.getenv("REDIS_MEMORY_TTL", str(REDIS_MEMORY_TTL)))
        )
        self.window_turns = (
            int(window_turns)
            if window_turns is not None
            else int(os.getenv("MEMORY_WINDOW_TURNS", str(MEMORY_WINDOW_TURNS)))
        )
        self._lock = threading.Lock()
        self._redis = redis_client
        self._redis_warned = False
        if self._redis is None and self.redis_url:
            self._redis = self._connect_redis(self.redis_url)
        self._init_sqlite()

    def _connect_redis(self, url: str) -> Any:
        try:
            import redis  # type: ignore
        except ImportError:
            print("[INFO] 'redis' package not installed; using SQLite cold layer only for memory.")
            return None

        try:
            client = redis.Redis.from_url(
                url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            client.ping()
            print(f"[SUCCESS] Connected Redis hot memory layer: {url}")
            return client
        except Exception as exc:
            print(f"[INFO] Redis unavailable at {url} ({exc}); falling back to SQLite memory.")
            return None

    def _connect_sqlite(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_sqlite(self) -> None:
        with self._lock, self._connect_sqlite() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    standalone_query TEXT NOT NULL DEFAULT '',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                    ON chat_messages(session_id, id);

                CREATE TABLE IF NOT EXISTS query_telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    standalone_query TEXT NOT NULL DEFAULT '',
                    top_rerank_score REAL,
                    reranker_used INTEGER NOT NULL DEFAULT 0,
                    web_search_used INTEGER NOT NULL DEFAULT 0,
                    doc_count INTEGER NOT NULL DEFAULT 0,
                    elapsed_sec REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );
                """
            )

    @property
    def redis_active(self) -> bool:
        return self._redis is not None

    @property
    def backend_summary(self) -> str:
        return "redis+sqlite" if self.redis_active else "sqlite"

    @staticmethod
    def _redis_key(session_id: str) -> str:
        return f"tmed:session:{session_id}"

    def _read_hot(self, session_id: str) -> Optional[Dict[str, Any]]:
        if self._redis is None:
            return None
        try:
            raw = self._redis.get(self._redis_key(session_id))
            if not raw:
                return None
            return json.loads(raw)
        except Exception as exc:
            if not self._redis_warned:
                self._redis_warned = True
                print(f"[WARNING] Redis read failed ({exc}); falling back to SQLite.")
            return None

    def _write_hot(self, session_id: str, payload: Dict[str, Any]) -> None:
        if self._redis is None:
            return
        try:
            self._redis.set(
                self._redis_key(session_id),
                json.dumps(payload, ensure_ascii=False),
                ex=self.redis_ttl,
            )
        except Exception as exc:
            if not self._redis_warned:
                self._redis_warned = True
                print(f"[WARNING] Redis write failed ({exc}); continuing with SQLite.")

    def _delete_hot(self, session_id: str) -> None:
        if self._redis is None:
            return
        try:
            self._redis.delete(self._redis_key(session_id))
        except Exception:
            pass

    def get_context(self, session_id: str) -> Dict[str, Any]:
        """Return {summary, recent_messages} for a session (Redis first, SQLite fallback)."""
        sid = (session_id or "").strip()
        if not sid:
            return {"summary": "", "recent_messages": []}

        hot = self._read_hot(sid)
        if hot is not None:
            return {
                "summary": str(hot.get("summary") or ""),
                "recent_messages": list(hot.get("recent_messages") or []),
            }

        limit_msgs = max(2, self.window_turns * 2)
        with self._lock, self._connect_sqlite() as conn:
            row = conn.execute(
                "SELECT summary FROM chat_sessions WHERE session_id = ?", (sid,)
            ).fetchone()
            summary = str(row["summary"]) if row else ""
            rows = conn.execute(
                """
                SELECT role, content
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (sid, limit_msgs),
            ).fetchall()

        recent = [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
        payload = {"summary": summary, "recent_messages": recent}
        if recent or summary:
            self._write_hot(sid, payload)
        return payload

    def get_session_history(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Return full durable message history from SQLite for UI session restore."""
        sid = (session_id or "").strip()
        if not sid:
            return []
        with self._lock, self._connect_sqlite() as conn:
            rows = conn.execute(
                """
                SELECT role, content, standalone_query, sources_json, created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (sid, limit),
            ).fetchall()

        messages = []
        for r in rows:
            try:
                sources = json.loads(r["sources_json"] or "[]")
            except Exception:
                sources = []
            messages.append(
                {
                    "role": r["role"],
                    "content": r["content"],
                    "standalone_query": r["standalone_query"],
                    "sources": sources,
                    "created_at": r["created_at"],
                }
            )
        return messages

    def save_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        standalone_query: str = "",
        sources: Optional[List[Dict[str, Any]]] = None,
        top_rerank_score: Optional[float] = None,
        reranker_used: bool = False,
        web_search_used: bool = False,
        elapsed_sec: float = 0.0,
    ) -> None:
        """Persist a completed QA turn to SQLite and refresh the Redis hot window."""
        sid = (session_id or "").strip()
        if not sid:
            return

        now = _utc_now()
        title = (user_message or "").strip()[:80]
        sources_json = json.dumps(sources or [], ensure_ascii=False)
        limit_msgs = max(2, self.window_turns * 2)

        with self._lock, self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (session_id, title, summary, created_at, updated_at)
                VALUES (?, ?, '', ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET updated_at = excluded.updated_at
                """,
                (sid, title, now, now),
            )
            conn.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, standalone_query, sources_json, created_at)
                VALUES (?, 'user', ?, ?, '[]', ?)
                """,
                (sid, user_message, standalone_query, now),
            )
            conn.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, standalone_query, sources_json, created_at)
                VALUES (?, 'assistant', ?, ?, ?, ?)
                """,
                (sid, assistant_message, standalone_query, sources_json, now),
            )
            conn.execute(
                """
                INSERT INTO query_telemetry (
                    session_id, question, standalone_query, top_rerank_score,
                    reranker_used, web_search_used, doc_count, elapsed_sec, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    user_message,
                    standalone_query,
                    top_rerank_score,
                    1 if reranker_used else 0,
                    1 if web_search_used else 0,
                    len(sources or []),
                    float(elapsed_sec),
                    now,
                ),
            )

            # Build compact rolling summary from older turns outside the active window.
            total_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chat_messages WHERE session_id = ?", (sid,)
            ).fetchone()
            total_msgs = int(total_row["cnt"]) if total_row else 0
            summary = ""
            if total_msgs > limit_msgs:
                older_user_rows = conn.execute(
                    """
                    SELECT content FROM chat_messages
                    WHERE session_id = ? AND role = 'user'
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (sid, max(1, (total_msgs - limit_msgs) // 2)),
                ).fetchall()
                topics = [r["content"].strip()[:100] for r in older_user_rows if r["content"].strip()]
                if topics:
                    summary = "Các chủ đề người dùng đã hỏi trước đó: " + "; ".join(topics[-5:])
                    conn.execute(
                        "UPDATE chat_sessions SET summary = ?, updated_at = ? WHERE session_id = ?",
                        (summary, now, sid),
                    )
            else:
                srow = conn.execute(
                    "SELECT summary FROM chat_sessions WHERE session_id = ?", (sid,)
                ).fetchone()
                summary = str(srow["summary"]) if srow else ""

            recent_rows = conn.execute(
                """
                SELECT role, content FROM chat_messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (sid, limit_msgs),
            ).fetchall()

        recent = [{"role": r["role"], "content": r["content"]} for r in reversed(recent_rows)]
        self._write_hot(sid, {"summary": summary, "recent_messages": recent})

    def clear_session(self, session_id: str) -> None:
        sid = (session_id or "").strip()
        if not sid:
            return
        self._delete_hot(sid)
        with self._lock, self._connect_sqlite() as conn:
            conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (sid,))
            conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (sid,))

    def list_sessions(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock, self._connect_sqlite() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.title, s.updated_at, COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON m.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


@lru_cache(maxsize=1)
def get_memory_store() -> MemoryStore:
    return MemoryStore()


def clear_memory_store_cache() -> None:
    get_memory_store.cache_clear()
