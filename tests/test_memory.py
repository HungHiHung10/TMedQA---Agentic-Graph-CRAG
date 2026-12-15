import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from modules.memory.store import MemoryStore
from modules.rag.graph import CRAGWorkflow


class FakeRedis:
    def __init__(self):
        self.store = {}
        self.ttls = {}
        self.get_calls = 0

    def get(self, key):
        self.get_calls += 1
        return self.store.get(key)

    def set(self, key, value, ex=None):
        self.store[key] = value
        self.ttls[key] = ex

    def delete(self, key):
        self.store.pop(key, None)
        self.ttls.pop(key, None)


class BrokenRedis:
    def get(self, key):
        raise ConnectionError("redis down")

    def set(self, key, value, ex=None):
        raise ConnectionError("redis down")

    def delete(self, key):
        raise ConnectionError("redis down")


class DummyRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.queries = []

    def invoke(self, question):
        self.queries.append(question)
        return list(self.docs)


class DummyChain:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        return self.response


class TestMemoryStoreAndWorkflow(unittest.TestCase):
    def test_redis_hot_and_sqlite_cold_persistence_and_rolling_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "memory.sqlite3"
            fake_redis = FakeRedis()
            mem = MemoryStore(
                db_path=db_path,
                redis_url="",
                redis_ttl=3600,
                window_turns=2,
                redis_client=fake_redis,
            )
            self.assertEqual(mem.backend_summary, "redis+sqlite")

            # Save 3 turns (exceeds window_turns=2 -> should populate rolling summary).
            for idx in range(1, 4):
                mem.save_turn(
                    session_id="sess-1",
                    user_message=f"Câu hỏi số {idx} về chứng tý",
                    assistant_message=f"Trả lời số {idx}",
                    standalone_query=f"Standalone {idx}",
                    sources=[{"id": 1, "source": "Nội Khoa YHCT"}],
                    top_rerank_score=0.85,
                    reranker_used=True,
                    elapsed_sec=1.5,
                )

            # Redis key was populated with TTL=3600
            self.assertIn("tmed:session:sess-1", fake_redis.store)
            self.assertEqual(fake_redis.ttls["tmed:session:sess-1"], 3600)

            ctx = mem.get_context("sess-1")
            self.assertEqual(len(ctx["recent_messages"]), 4)  # window_turns=2 => 4 messages
            self.assertIn("Câu hỏi số 1", ctx["summary"])
            self.assertGreaterEqual(fake_redis.get_calls, 1)

            # Full history is preserved in SQLite Cold Layer
            full_hist = mem.get_session_history("sess-1")
            self.assertEqual(len(full_hist), 6)
            self.assertEqual(full_hist[1]["sources"][0]["source"], "Nội Khoa YHCT")

            # Clear session wipes both Redis and SQLite
            mem.clear_session("sess-1")
            self.assertNotIn("tmed:session:sess-1", fake_redis.store)
            self.assertEqual(mem.get_session_history("sess-1"), [])

    def test_broken_redis_falls_back_gracefully_to_sqlite(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "memory.sqlite3"
            mem = MemoryStore(
                db_path=db_path,
                redis_url="",
                window_turns=2,
                redis_client=BrokenRedis(),
            )
            mem.save_turn(
                session_id="sess-2",
                user_message="Chứng tý là gì?",
                assistant_message="Chứng tý là bệnh đau nhức khớp.",
            )
            ctx = mem.get_context("sess-2")
            self.assertEqual(len(ctx["recent_messages"]), 2)
            self.assertEqual(ctx["recent_messages"][0]["content"], "Chứng tý là gì?")

    def test_contextualize_query_skips_turn_1_and_rewrites_follow_up(self):
        docs = [Document(page_content="Cách điều trị chứng tý dùng Độc hoạt ký sinh thang.", metadata={"source": "docA"})]
        retriever = DummyRetriever(docs)
        contextualizer = DummyChain("Cách điều trị chứng tý theo Y học cổ truyền?")
        rewriter = DummyChain("rewritten")
        generator = DummyChain("Điều trị chứng tý bằng Độc hoạt ký sinh thang [1].")

        workflow = CRAGWorkflow(
            retriever=retriever,
            rewriter_chain=rewriter,
            generator_chain=generator,
            contextualizer_chain=contextualizer,
            top_k=2,
            rerank_threshold=0.25,
        ).compile()

        fake_rerank = lambda q, ds: [(d, 0.9, 0.9) for d in ds]

        with patch("modules.rag.graph.rerank_documents", side_effect=fake_rerank):
            # Turn 1: no history -> contextualizer must NOT be called
            r1 = workflow.invoke({"question": "Chứng tý là gì?", "chat_history": [], "documents": [], "generation": ""})
            self.assertEqual(len(contextualizer.calls), 0)
            self.assertEqual(retriever.queries[0], "Chứng tý là gì?")

            # Turn 2: follow-up with history -> contextualizer MUST rewrite query before retrieval
            r2 = workflow.invoke(
                {
                    "question": "Cách điều trị nó như thế nào?",
                    "chat_history": [
                        {"role": "user", "content": "Chứng tý là gì?"},
                        {"role": "assistant", "content": "Chứng tý là bệnh đau nhức khớp."},
                    ],
                    "documents": [],
                    "generation": "",
                }
            )
            self.assertEqual(len(contextualizer.calls), 1)
            self.assertEqual(r2["standalone_question"], "Cách điều trị chứng tý theo Y học cổ truyền?")
            self.assertEqual(retriever.queries[1], "Cách điều trị chứng tý theo Y học cổ truyền?")
            self.assertIn("Chứng tý là gì?", generator.calls[1]["chat_history"])


if __name__ == "__main__":
    unittest.main()
