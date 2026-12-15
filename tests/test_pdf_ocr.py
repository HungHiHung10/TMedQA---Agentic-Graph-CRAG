import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz  # PyMuPDF

from modules.ingestion.loaders import load_document_text
from modules.ingestion.pdf_ocr import extract_pdf_text, ocr_image_bytes_with_openrouter


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._data = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestPdfOcr(unittest.TestCase):
    def test_text_layer_pdf_skips_vision_ocr(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "text_sample.pdf"
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text(
                (50, 72),
                "CHUONG 1: BENH CAM MAO\n"
                "Cam mao phong han la chung benh do phong han xam nhap vao bieu, "
                "trieu chung so lanh, sot nhe, khong mo hoi, mach phu khan.",
            )
            doc.save(str(pdf_path))
            doc.close()

            with patch("modules.ingestion.pdf_ocr.ocr_image_bytes_with_openrouter") as mock_ocr:
                text = load_document_text(str(pdf_path))

            mock_ocr.assert_not_called()
            self.assertIn("BENH CAM MAO", text)
            self.assertIn("phong han", text)

    def test_scanned_pdf_uses_openrouter_ocr_and_caches_result(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "scan_sample.pdf"
            cache_root = Path(tmpdir) / "user_sources"
            doc = fitz.open()
            doc.new_page()  # Blank/image-only page with 0 embedded text chars
            doc.save(str(pdf_path))
            doc.close()

            with patch("modules.ingestion.pdf_ocr.USER_SOURCES_DIR", cache_root), \
                 patch(
                     "modules.ingestion.pdf_ocr.ocr_image_bytes_with_openrouter",
                     return_value="# CHỨNG TÝ\nĐau nhức khớp xương do phong hàn thấp.",
                 ) as mock_ocr:
                first = extract_pdf_text(str(pdf_path), use_cache=True)
                second = extract_pdf_text(str(pdf_path), use_cache=True)

            self.assertEqual(mock_ocr.call_count, 1)
            self.assertEqual(first, second)
            self.assertIn("CHỨNG TÝ", first)

    def test_openrouter_vision_fallback_chain(self):
        calls = []

        def fake_urlopen(req, timeout=60.0):
            payload = json.loads(req.data.decode("utf-8"))
            calls.append(payload["model"])
            if payload["model"] == "model-a:free":
                raise RuntimeError("429 rate limited")
            return _FakeHTTPResponse(
                {"choices": [{"message": {"content": "Bài thuốc Quế chi thang gồm Quế chi 12g."}}]}
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            text = ocr_image_bytes_with_openrouter(
                b"\x89PNG\r\n\x1a\nfake",
                models=["model-a:free", "model-b:free"],
                api_key="test-key",
            )

        self.assertEqual(calls, ["model-a:free", "model-b:free"])
        self.assertIn("Quế chi thang", text)


if __name__ == "__main__":
    unittest.main()
