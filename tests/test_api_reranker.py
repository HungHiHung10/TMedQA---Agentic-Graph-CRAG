import io
import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from langchain_core.documents import Document

from modules.rag.api_reranker import (
    APIReranker,
    get_last_used_reranker,
    get_reranker_cooldowns,
    reset_reranker_cooldowns,
)
from modules.rag.chains import clear_reranker_cache, rerank_documents, rerank_documents_multi


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestAPIReranker(unittest.TestCase):
    def setUp(self):
        reset_reranker_cooldowns()
        clear_reranker_cache()

    def tearDown(self):
        reset_reranker_cooldowns()
        clear_reranker_cache()

    def test_jina_api_reranker_scores_and_clamps_negative_oos(self):
        specs = [("jina", "jina-reranker-v3", "https://api.jina.ai/v1/rerank", "fake-key")]
        api_reranker = APIReranker(specs=specs)

        docs = [
            Document(page_content="Đoạn 0 liên quan", metadata={"chunk_id": "c0"}),
            Document(page_content="Đoạn 1 không liên quan", metadata={"chunk_id": "c1"}),
        ]
        fake_body = {
            "results": [
                {"index": 0, "relevance_score": 0.72},
                {"index": 1, "relevance_score": -0.08},
            ]
        }

        with patch("modules.rag.chains.get_reranker", return_value=api_reranker), \
             patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(fake_body)):
            ranked = rerank_documents("viêm loét dạ dày", docs)

        self.assertIsNotNone(ranked)
        self.assertEqual(ranked[0][0].metadata["chunk_id"], "c0")
        self.assertEqual(ranked[0][1], 0.72)
        self.assertEqual(ranked[0][0].metadata["rerank_provider"], "jina:jina-reranker-v3")
        # Negative OOS score clamped to 0.0 while preserving raw score
        self.assertEqual(ranked[1][1], 0.0)
        self.assertEqual(ranked[1][2], -0.08)
        self.assertEqual(get_last_used_reranker(), "jina:jina-reranker-v3")

    def test_429_triggers_cooldown_and_fails_over_to_cohere(self):
        specs = [
            ("jina", "jina-reranker-v3", "https://api.jina.ai/v1/rerank", "k-jina"),
            ("cohere", "rerank-v3.5", "https://api.cohere.com/v2/rerank", "k-cohere"),
        ]
        api_reranker = APIReranker(specs=specs)
        called_urls = []

        def fake_urlopen(req, timeout=15):
            called_urls.append(req.full_url)
            if "jina" in req.full_url:
                raise urllib.error.HTTPError(
                    req.full_url, 429, "Too Many Requests", {"Retry-After": "45"}, io.BytesIO(b"rate limit")
                )
            return _FakeHTTPResponse({"results": [{"index": 0, "relevance_score": 0.88}]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res1 = api_reranker.score_documents("trúng thử", ["Trúng thử là bệnh cảm nắng"])
            res2 = api_reranker.score_documents("cảm mạo", ["Cảm mạo do phong hàn"])

        self.assertEqual(res1, ([0.88], "cohere:rerank-v3.5"))
        self.assertEqual(res2, ([0.88], "cohere:rerank-v3.5"))
        self.assertIn("jina:jina-reranker-v3", get_reranker_cooldowns())
        # Second call skipped cooled-down Jina completely!
        self.assertEqual(called_urls, [
            "https://api.jina.ai/v1/rerank",
            "https://api.cohere.com/v2/rerank",
            "https://api.cohere.com/v2/rerank",
        ])

    def test_multi_group_api_rerank_scores_voyage_data_schema(self):
        specs = [("voyage", "rerank-2.5", "https://api.voyageai.com/v1/rerank", "k-voy")]
        api_reranker = APIReranker(specs=specs, max_workers=2)
        d1 = Document(page_content="A", metadata={"chunk_id": "1"})
        d2 = Document(page_content="B", metadata={"chunk_id": "2"})

        def fake_urlopen(req, timeout=15):
            return _FakeHTTPResponse({"data": [{"index": 1, "relevance_score": 0.91}, {"index": 0, "relevance_score": 0.12}]})

        with patch("modules.rag.chains.get_reranker", return_value=api_reranker), \
             patch("urllib.request.urlopen", side_effect=fake_urlopen):
            grouped = rerank_documents_multi([("q1", [d1, d2]), ("q2", [d1, d2])])

        self.assertEqual(len(grouped), 2)
        self.assertEqual(grouped[0][0][0].metadata["chunk_id"], "2")
        self.assertEqual(grouped[1][0][0].metadata["chunk_id"], "2")
        self.assertEqual(grouped[0][0][0].metadata["rerank_provider"], "voyage:rerank-2.5")

    def test_backend_local_bypasses_api_keys(self):
        env = {
            "RERANKER_ENABLED": "true",
            "RERANKER_BACKEND": "local",
            "JINA_API_KEY": "jina_test_key",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch("modules.rag.chains._load_local_reranker", return_value="LOCAL_MODEL") as mock_local:
            clear_reranker_cache()
            from modules.rag.chains import get_reranker

            r = get_reranker()
        self.assertEqual(r, "LOCAL_MODEL")
        mock_local.assert_called_once()


if __name__ == "__main__":
    unittest.main()
