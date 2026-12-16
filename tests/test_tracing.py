import os
import sys
import types
import unittest
from unittest.mock import patch

from modules.observability import tracing


class TestObservabilityTracing(unittest.TestCase):
    def test_disabled_by_default_without_env_keys(self):
        clean_env = {
            "LANGFUSE_ENABLED": "",
            "LANGFUSE_PUBLIC_KEY": "",
            "LANGFUSE_SECRET_KEY": "",
            "LANGSMITH_TRACING": "",
            "LANGCHAIN_TRACING_V2": "",
            "LANGSMITH_API_KEY": "",
            "LANGCHAIN_API_KEY": "",
        }
        with patch.dict(os.environ, clean_env, clear=False):
            status = tracing.get_tracing_status()
            self.assertFalse(status["enabled"])
            self.assertEqual(status["summary"], "disabled")

            cfg = tracing.build_trace_config(session_id="sess_1", trace_name="chat")
            self.assertEqual(cfg["run_name"], "chat")
            self.assertEqual(cfg["metadata"]["session_id"], "sess_1")
            self.assertNotIn("callbacks", cfg)

    def test_langsmith_env_mirroring_and_status(self):
        env = {
            "LANGFUSE_PUBLIC_KEY": "",
            "LANGFUSE_SECRET_KEY": "",
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "lsv2_test_key",
            "LANGSMITH_PROJECT": "TMed-QA-Prod",
            "LANGCHAIN_TRACING_V2": "",
            "LANGCHAIN_API_KEY": "",
            "LANGCHAIN_PROJECT": "",
        }
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("LANGCHAIN_TRACING_V2", None)
            os.environ.pop("LANGCHAIN_API_KEY", None)
            os.environ.pop("LANGCHAIN_PROJECT", None)

            status = tracing.get_tracing_status()
            self.assertTrue(status["enabled"])
            self.assertEqual(status["summary"], "langsmith")
            self.assertEqual(status["langsmith_project"], "TMed-QA-Prod")
            self.assertEqual(os.environ.get("LANGCHAIN_TRACING_V2"), "true")
            self.assertEqual(os.environ.get("LANGCHAIN_API_KEY"), "lsv2_test_key")
            self.assertEqual(os.environ.get("LANGCHAIN_PROJECT"), "TMed-QA-Prod")

    def test_langfuse_v3_handler_injected_and_flushed(self):
        flushed = []

        class FakeV3Handler:
            def flush(self):
                flushed.append("cb")

        fake_lf = types.ModuleType("langfuse")
        fake_lf.get_client = lambda: types.SimpleNamespace(flush=lambda: flushed.append("client"))
        fake_lf_lc = types.ModuleType("langfuse.langchain")
        fake_lf_lc.CallbackHandler = FakeV3Handler

        env = {
            "LANGFUSE_ENABLED": "true",
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "LANGFUSE_HOST": "http://localhost:3000",
            "LANGSMITH_TRACING": "",
            "LANGCHAIN_TRACING_V2": "",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch.dict(sys.modules, {"langfuse": fake_lf, "langfuse.langchain": fake_lf_lc}):
            status = tracing.get_tracing_status()
            self.assertEqual(status["summary"], "langfuse")
            self.assertEqual(status["langfuse_host"], "http://localhost:3000")

            cfg = tracing.build_trace_config(session_id="s42", tags=["eval", "v3"])
            self.assertEqual(len(cfg.get("callbacks") or []), 1)
            self.assertIsInstance(cfg["callbacks"][0], FakeV3Handler)
            self.assertEqual(cfg["metadata"]["langfuse_session_id"], "s42")
            self.assertEqual(cfg["metadata"]["langfuse_tags"], ["eval", "v3"])

            tracing.flush_traces(cfg)
            self.assertIn("cb", flushed)
            self.assertIn("client", flushed)

    def test_langfuse_disabled_flag_overrides_keys(self):
        env = {
            "LANGFUSE_ENABLED": "false",
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "LANGSMITH_TRACING": "",
            "LANGCHAIN_TRACING_V2": "",
        }
        with patch.dict(os.environ, env, clear=False):
            status = tracing.get_tracing_status()
            self.assertFalse(status["enabled"])
            cfg = tracing.build_trace_config(session_id="s1")
            self.assertNotIn("callbacks", cfg)


if __name__ == "__main__":
    unittest.main()
