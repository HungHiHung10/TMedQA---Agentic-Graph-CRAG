from pathlib import Path
import unittest

from langchain_core.documents import Document

from modules.models import HashingEmbeddingBackend
from modules.retrieval.artifact_store import (
    ArtifactHybridStore,
    find_latest_embedding_run,
)
from modules.settings import FILES


class TestArtifactRetrieval(unittest.TestCase):
    def test_builtin_ocr_docx_paths_exist(self):
        for key in ("noi_khoa_gs_chau", "benh_ngu_quan", "nhi_khoa", "noi_khoa_general"):
            self.assertTrue(
                Path(FILES[key]).exists(),
                f"Expected built-in source for {key} to exist at {FILES[key]}",
            )

    def test_find_latest_embedding_run(self):
        run_dir = find_latest_embedding_run()
        self.assertIsNotNone(run_dir)
        self.assertTrue((run_dir / "manifest.json").is_file())
        self.assertTrue((run_dir / "dense.npy").is_file())
        self.assertTrue((run_dir / "sparse_bm25.npz").is_file())

    def test_bm25_and_rrf_on_real_artifact_with_dim_mismatch_fallback(self):
        run_dir = find_latest_embedding_run()
        self.assertIsNotNone(run_dir)
        # Hashing backend is 384d while artifact dense is 768d -> must fall back gracefully to BM25.
        store = ArtifactHybridStore.from_run_dir(
            run_dir=run_dir,
            embedding_model=HashingEmbeddingBackend(dimensions=384),
        )
        self.assertEqual(len(store.documents), 4905)
        self.assertEqual(store.rrf_constant, 60)

        retriever = store.as_retriever(search_kwargs={"k": 10, "rrf_candidate_k": 30})
        docs = retriever.invoke("Triệu chứng của ế cách và phiên vị là gì?")
        self.assertGreaterEqual(len(docs), 3)
        top_text = docs[0].page_content.lower()
        self.assertIn("ế cách", top_text)
        self.assertIn("phiên vị", top_text)
        self.assertEqual(docs[0].metadata["retrieval_method"], "hybrid_rrf")
        self.assertGreater(docs[0].metadata["bm25_score"], 0.0)

    def test_uploaded_user_documents_are_searchable_in_artifact_store(self):
        run_dir = find_latest_embedding_run()
        self.assertIsNotNone(run_dir)
        custom_doc = Document(
            page_content="Hội chứng Zyxelmed đặc hiệu có triệu chứng phát sáng màu xanh lục.",
            metadata={"source": "user:custom_note.txt", "section": "Ghi chú riêng"},
        )
        store = ArtifactHybridStore.from_run_dir(
            run_dir=run_dir,
            embedding_model=HashingEmbeddingBackend(dimensions=384),
            user_documents=[custom_doc],
        )
        retriever = store.as_retriever(search_kwargs={"k": 5, "rrf_candidate_k": 20})
        docs = retriever.invoke("Triệu chứng hội chứng Zyxelmed là gì?")
        sources = [doc.metadata.get("source") for doc in docs]
        self.assertIn("user:custom_note.txt", sources)

    def test_asymmetric_neighbor_expansion_interval_merge_and_book_boundary(self):
        run_dir = find_latest_embedding_run()
        self.assertIsNotNone(run_dir)
        store = ArtifactHybridStore.from_run_dir(
            run_dir=run_dir,
            embedding_model=HashingEmbeddingBackend(dimensions=384),
        )
        # Chunks 31 (ĐẠI CƯƠNG Trúng thử) and 32 (CHỨNG TRỊ Trúng thử) are adjacent
        # and chunk 35 is the new disease heading TRÚNG PHONG.
        d31 = Document(page_content=store.documents[31].page_content, metadata={**store.documents[31].metadata, "rerank_score": 0.9})
        d32 = Document(page_content=store.documents[32].page_content, metadata={**store.documents[32].metadata, "rerank_score": 0.8})
        expanded = store.expand_and_merge_neighbors([d31, d32], window_before=1, window_after=2)

        # Overlapping windows [31..33] and [31..34] must merge into ONE continuous block [31..34]
        # and STOP before chunk 35 (TRÚNG PHONG).
        self.assertEqual(len(expanded), 1)
        self.assertEqual(expanded[0].metadata["expanded_range"], "31-34")
        self.assertEqual(expanded[0].metadata["rerank_score"], 0.9)
        self.assertIn("Trúng thử", expanded[0].page_content)
        self.assertNotIn("Trúng phong là chứng bệnh", expanded[0].page_content)

    def test_v5_formula_gia_giam_never_overwrites_disease_and_continuation_gets_header(self):
        run_dir = find_latest_embedding_run()
        self.assertIsNotNone(run_dir)
        store = ArtifactHybridStore.from_run_dir(
            run_dir=run_dir,
            embedding_model=HashingEmbeddingBackend(dimensions=384),
        )
        # Bug 1: "BÁT VỊ HOÀN GIA GIẢM (KIM QUỸ YẾU LƯỢC)" must NOT overwrite "ĐÁI DẦM"
        self.assertEqual(store.documents[2309].metadata.get("parent_heading"), "ĐÁI DẦM")
        self.assertIn("đái dầm", store.documents[2309].page_content.lower())
        self.assertEqual(store.documents[2312].metadata.get("parent_heading"), "ĐÁI DẦM")
        self.assertTrue(store.documents[2312].page_content.startswith("[ĐÁI DẦM"))

        # Bug 2: Continuation chunk 1951 under "VIÊM AMIDAN > 1.1. Thể nhẹ" must get [VIÊM AMIDAN - ...]
        self.assertEqual(store.documents[1951].metadata.get("parent_heading"), "VIÊM AMIDAN")
        self.assertTrue(store.documents[1951].page_content.startswith("[VIÊM AMIDAN"))


if __name__ == "__main__":
    unittest.main()
