import unittest
from types import SimpleNamespace

from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from modules.models import (
    ResilientFallbackLLM,
    _classify_llm_error,
    get_last_used_provider,
    get_provider_cooldowns,
    reset_provider_cooldowns,
)


class FakeAPIError(Exception):
    def __init__(self, message: str, status_code: int = None, retry_after: str = None):
        super().__init__(message)
        self.status_code = status_code
        headers = {"retry-after": retry_after} if retry_after is not None else {}
        self.response = SimpleNamespace(status_code=status_code, headers=headers)


class StubModel:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def invoke(self, input, config=None):
        self.calls += 1
        idx = min(self.calls - 1, len(self.outcomes) - 1)
        outcome = self.outcomes[idx]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class TestLLMResilience(unittest.TestCase):
    def setUp(self):
        reset_provider_cooldowns()

    def tearDown(self):
        reset_provider_cooldowns()

    def test_429_triggers_cooldown_and_subsequent_calls_skip_primary(self):
        primary = StubModel([FakeAPIError("Rate limit reached (429)", status_code=429)])
        secondary = StubModel([AIMessage(content="ok-from-gemini")])

        llm = ResilientFallbackLLM(
            candidates=[("groq:qwen3", primary), ("gemini:2.5-flash", secondary)],
            purpose="generation",
            backoff_base_seconds=0.01,
        )

        # Call 1: primary fails with 429 -> instant failover to secondary
        out1 = llm.invoke("hello")
        self.assertEqual(out1.content, "ok-from-gemini")
        self.assertEqual(primary.calls, 1)
        self.assertEqual(secondary.calls, 1)
        self.assertEqual(get_last_used_provider("generation"), "gemini:2.5-flash")
        self.assertIn("groq:qwen3", get_provider_cooldowns())

        # Call 2: primary is in cooldown -> skipped completely (0 calls to primary!)
        out2 = llm.invoke("hello again")
        self.assertEqual(out2.content, "ok-from-gemini")
        self.assertEqual(primary.calls, 1)
        self.assertEqual(secondary.calls, 2)

    def test_error_classification_rpm_vs_daily_vs_retry_after_vs_auth(self):
        kind_rpm, cd_rpm, ret_rpm = _classify_llm_error(
            FakeAPIError("Rate limit reached, try again in 45s", status_code=429)
        )
        self.assertEqual(kind_rpm, "429-rpm")
        self.assertEqual(cd_rpm, 45.0)
        self.assertTrue(ret_rpm)

        kind_hdr, cd_hdr, _ = _classify_llm_error(
            FakeAPIError("Too many requests", status_code=429, retry_after="90")
        )
        self.assertEqual(kind_hdr, "429-rpm")
        self.assertEqual(cd_hdr, 90.0)

        kind_daily, cd_daily, ret_daily = _classify_llm_error(
            FakeAPIError("Tokens per day (TPD) quota exceeded", status_code=429)
        )
        self.assertEqual(kind_daily, "429-daily")
        self.assertGreaterEqual(cd_daily, 600.0)
        self.assertFalse(ret_daily)

        kind_auth, cd_auth, ret_auth = _classify_llm_error(
            FakeAPIError("Invalid API key", status_code=401)
        )
        self.assertEqual(kind_auth, "http-401")
        self.assertGreaterEqual(cd_auth, 900.0)
        self.assertFalse(ret_auth)

    def test_last_resort_exponential_backoff_recovers_from_transient_429(self):
        primary = StubModel([FakeAPIError("Rate limit", status_code=429)])
        last_resort = StubModel([
            FakeAPIError("Rate limit burst", status_code=429),
            AIMessage(content="recovered-on-retry"),
        ])

        llm = ResilientFallbackLLM(
            candidates=[("groq:qwen3", primary), ("gemini:2.5-flash", last_resort)],
            purpose="planner",
            max_last_resort_retries=2,
            backoff_base_seconds=0.005,
        )

        out = llm.invoke("plan me")
        self.assertEqual(out.content, "recovered-on-retry")
        self.assertEqual(primary.calls, 1)
        self.assertEqual(last_resort.calls, 2)
        self.assertEqual(get_last_used_provider("planner"), "gemini:2.5-flash")

    def test_empty_reasoning_response_fails_over_and_works_in_lcel_pipe(self):
        starved = StubModel([AIMessage(content="")])
        healthy = StubModel([AIMessage(content='{"ok": true}')])

        llm = ResilientFallbackLLM(
            candidates=[("groq-fallback:gpt-oss", starved), ("gemini:2.5-flash", healthy)],
            purpose="judge",
            backoff_base_seconds=0.005,
        )
        chain = ChatPromptTemplate.from_template("{q}") | llm | StrOutputParser()
        text = chain.invoke({"q": "test"})
        self.assertEqual(text, '{"ok": true}')
        self.assertEqual(starved.calls, 1)
        self.assertEqual(healthy.calls, 1)
        self.assertEqual(get_last_used_provider("judge"), "gemini:2.5-flash")

    def test_permanent_401_does_not_waste_last_resort_retries(self):
        bad_key = StubModel([FakeAPIError("Unauthorized", status_code=401)])
        llm = ResilientFallbackLLM(
            candidates=[("openrouter:free", bad_key)],
            purpose="generation",
            max_last_resort_retries=2,
            backoff_base_seconds=0.005,
        )
        with self.assertRaises(FakeAPIError):
            llm.invoke("hi")
        self.assertEqual(bad_key.calls, 1)


if __name__ == "__main__":
    unittest.main()
