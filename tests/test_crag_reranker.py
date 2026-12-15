import os
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from modules.rag.graph import CRAGWorkflow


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


class TestCRAGRerankerWorkflow(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            Document(page_content="Đoạn 1 không liên quan lắm.", metadata={"source": "docA", "rrf_score": 0.03}),
            Document(page_content="Ế cách và phiên vị là bệnh do vị khí không giáng.", metadata={"source": "docB", "rrf_score": 0.025}),
            Document(page_content="Đoạn 3 ít liên quan.", metadata={"source": "docC", "rrf_score": 0.02}),
        ]

    def test_reranker_passes_high_score_docs_without_web_search(self):
        retriever = DummyRetriever(self.candidates)
        rewriter = DummyChain("rewritten query")
        generator = DummyChain("Trả lời chuẩn [1].")

        def fake_rerank(question, docs):
            # Promote docB to #1 above threshold; demote others below threshold.
            return [
                (Document(page_content=docs[1].page_content, metadata={**docs[1].metadata, "rerank_score": 0.91}), 0.91, 2.3),
                (Document(page_content=docs[0].page_content, metadata={**docs[0].metadata, "rerank_score": 0.12}), 0.12, -2.0),
                (Document(page_content=docs[2].page_content, metadata={**docs[2].metadata, "rerank_score": 0.05}), 0.05, -2.9),
            ]

        with patch.dict(os.environ, {"ENABLE_WEB_SEARCH": "true"}):
            workflow = CRAGWorkflow(
                retriever=retriever,
                rewriter_chain=rewriter,
                generator_chain=generator,
                top_k=2,
                rerank_threshold=0.35,
            ).compile()

            with patch("modules.rag.graph.rerank_documents", side_effect=fake_rerank):
                result = workflow.invoke({"question": "Ế cách là gì?", "documents": [], "generation": "", "reranker_used": False})

        self.assertTrue(result["reranker_used"])
        self.assertEqual(result["web_search_needed"], "No")
        self.assertEqual(len(result["documents"]), 1)
        self.assertEqual(result["documents"][0].metadata["source"], "docB")
        self.assertEqual(len(rewriter.calls), 0)
        self.assertEqual(len(generator.calls), 1)
        self.assertEqual(result["generation"], "Trả lời chuẩn [1].")

    def test_reranker_below_threshold_triggers_rewrite_and_web_search(self):
        retriever = DummyRetriever(self.candidates)
        rewriter = DummyChain("từ khóa tìm kiếm YHCT")
        generator = DummyChain("Trả lời từ web [1].")

        def fake_low_rerank(question, docs):
            return [
                (Document(page_content=d.page_content, metadata={**d.metadata, "rerank_score": 0.1}), 0.1, -2.2)
                for d in docs
            ]

        fake_ddg_results = [{"title": "T1", "href": "https://example.com", "body": "Nội dung web"}]

        with patch.dict(os.environ, {"ENABLE_WEB_SEARCH": "true"}):
            workflow = CRAGWorkflow(
                retriever=retriever,
                rewriter_chain=rewriter,
                generator_chain=generator,
                top_k=2,
                rerank_threshold=0.35,
            ).compile()

            with patch("modules.rag.graph.rerank_documents", side_effect=fake_low_rerank), \
                 patch("modules.rag.graph.DDGS") as mock_ddgs:
                mock_ddgs.return_value.__enter__.return_value.text.return_value = fake_ddg_results
                result = workflow.invoke({"question": "Câu hỏi ngoài sách?", "documents": [], "generation": "", "reranker_used": False})

        self.assertTrue(result["reranker_used"])
        self.assertEqual(result["web_search_needed"], "Yes")
        self.assertEqual(len(rewriter.calls), 1)
        self.assertEqual(len(result["documents"]), 1)
        self.assertEqual(result["documents"][0].metadata["source"], "duckduckgo_search")
        self.assertEqual(result["generation"], "Trả lời từ web [1].")

    def test_reranker_unavailable_falls_back_to_rrf_top_k(self):
        retriever = DummyRetriever(self.candidates)
        rewriter = DummyChain("rewritten")
        generator = DummyChain("Trả lời fallback RRF [1].")

        with patch.dict(os.environ, {"ENABLE_WEB_SEARCH": "true"}):
            workflow = CRAGWorkflow(
                retriever=retriever,
                rewriter_chain=rewriter,
                generator_chain=generator,
                top_k=2,
                rerank_threshold=0.35,
            ).compile()

            with patch("modules.rag.graph.rerank_documents", return_value=None):
                result = workflow.invoke({"question": "Ế cách là gì?", "documents": [], "generation": "", "reranker_used": False})

        self.assertFalse(result["reranker_used"])
        self.assertEqual(result["web_search_needed"], "No")
        self.assertEqual(len(result["documents"]), 2)
        self.assertEqual([d.metadata["source"] for d in result["documents"]], ["docA", "docB"])
        self.assertEqual(len(rewriter.calls), 0)

    def test_rerank_documents_does_not_double_sigmoid_when_activation_is_sigmoid(self):
        from modules.rag.chains import rerank_documents

        class Sigmoid:
            pass

        class FakeCrossEncoder:
            activation_fn = Sigmoid()

            def predict(self, pairs, batch_size=16, show_progress_bar=False):
                return [0.0, 0.85, 0.2]

        with patch("modules.rag.chains.get_reranker", return_value=FakeCrossEncoder()):
            ranked = rerank_documents("test", self.candidates)

        self.assertIsNotNone(ranked)
        scores = [round(score, 4) for _, score, _ in ranked]
        self.assertEqual(scores, [0.85, 0.2, 0.0])

    def test_chitchat_bypasses_retrieval_reranker_and_generator(self):
        retriever = DummyRetriever(self.candidates)
        rewriter = DummyChain("rewritten")
        generator = DummyChain("should not be called")

        workflow = CRAGWorkflow(
            retriever=retriever,
            rewriter_chain=rewriter,
            generator_chain=generator,
            top_k=2,
        ).compile()

        result = workflow.invoke({"question": "chào bạn", "documents": [], "generation": ""})
        self.assertTrue(result["is_chitchat"])
        self.assertEqual(result["documents"], [])
        self.assertEqual(len(retriever.queries), 0)
        self.assertEqual(len(generator.calls), 0)
        self.assertIn("TMed-QA", result["generation"])

    def test_greeting_with_medical_question_still_enters_rag(self):
        self.assertFalse(CRAGWorkflow._is_chitchat("chào bạn, chứng tý là gì?"))
        self.assertTrue(CRAGWorkflow._is_chitchat("chào bạn"))
        self.assertTrue(CRAGWorkflow._is_chitchat("cảm ơn bạn nhiều!"))
        self.assertTrue(CRAGWorkflow._is_chitchat("hello"))

    def test_formatting_vietnamese_disclaimer_no_duplicate_and_clean_abstention(self):
        from modules.ui.formatting import ABSTENTION_PREFIX, finalize_answer

        # Vietnamese query without the old 8 words must still produce Vietnamese disclaimer
        q_vn = "Uống 2 ngày bé cầm tiêu chảy rồi, tôi cho uống thêm 5 ngày nữa nhé?"
        out_vn = finalize_answer(
            q_vn,
            "Không nên uống thêm.\n\nLưu ý: Câu trả lời chỉ dùng để tham khảo từ tài liệu đã nạp, không thay thế chẩn đoán hoặc điều trị của nhân viên y tế.",
            self.candidates[:1],
        )
        self.assertIn("Nguồn:", out_vn)
        self.assertNotIn("Note:", out_vn)
        self.assertEqual(out_vn.count("Lưu ý: Câu trả lời chỉ dùng để tham khảo"), 1)

        # Pure abstention must NOT include junk Sources list
        out_abs = finalize_answer("Secukinumab 2026 ghi liều bao nhiêu?", ABSTENTION_PREFIX, self.candidates)
        self.assertNotIn("Nguồn:", out_abs)
        self.assertNotIn("Sources:", out_abs)
        self.assertIn("Lưu ý:", out_abs)

    def test_unified_planner_fast_path_vs_complex_stratified_book_filter(self):
        class BookAwareRetriever:
            def __init__(self):
                self.calls = []

            def invoke(self, question, book_filter=None, audience=None, k=None):
                self.calls.append((question, book_filter, audience, k))
                if book_filter == "nhi_khoa":
                    return [Document(page_content="Nhi khoa Hoắc hương 120g", metadata={"source": "nhi-khoa-y-hoc-co-truyen.docx", "chunk_id": "nk1"})]
                return [Document(page_content="Nội khoa Hoắc hương 40g", metadata={"source": "noi-khoa-y-hoc-co-truyen.docx", "chunk_id": "nkh1"})]

        retriever = BookAwareRetriever()
        planner = DummyChain(
            '{"intent": "medical", "audience": "pediatric", "sub_queries": ['
            '{"query": "Hoắc hương chính khí tán thành phần liều lượng", "book_filter": "noi_khoa"},'
            '{"query": "Hoắc hương chính khí tán thành phần liều lượng", "book_filter": "nhi_khoa"}'
            ']}'
        )
        generator = DummyChain("So sánh xong [1] [2].")
        workflow = CRAGWorkflow(
            retriever=retriever,
            rewriter_chain=DummyChain("rw"),
            generator_chain=generator,
            planner_chain=planner,
            top_k=4,
        ).compile()

        fake_rerank = lambda q, ds: [(d, 0.9, 0.9) for d in ds]
        with patch("modules.rag.graph.rerank_documents", side_effect=fake_rerank):
            # Simple query -> fast-path skips planner LLM
            workflow.invoke({"question": "Chứng tý là gì?", "documents": [], "generation": ""})
            self.assertEqual(len(planner.calls), 0)

            # Complex cross-book query -> calls planner LLM once, passes book_filter to both books
            res = workflow.invoke({
                "question": "So sánh thành phần, liều lượng bài Hoắc hương chính khí tán giữa sách Nội khoa YHCT và sách Nhi khoa YHCT?",
                "documents": [],
                "generation": "",
            })
            self.assertEqual(len(planner.calls), 1)
            self.assertEqual(res["audience"], "pediatric")
            sources = {d.metadata["source"] for d in res["documents"]}
            self.assertEqual(sources, {"noi-khoa-y-hoc-co-truyen.docx", "nhi-khoa-y-hoc-co-truyen.docx"})
            self.assertEqual(generator.calls[-1]["audience"], "pediatric")


if __name__ == "__main__":
    unittest.main()
