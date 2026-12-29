"""Tests for gpt-oss-120b handling, error propagation, and casual chat routing."""

from types import SimpleNamespace

import pytest

from legal_assistant.core.exceptions import LLMError
from legal_assistant.services.llm_service import GroqLLM
from legal_assistant.services.query_understanding import QueryUnderstandingService
from legal_assistant.services.rag_chain import RAGChainService


class _FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        content, finish_reason = outcome
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                    finish_reason=finish_reason,
                )
            ]
        )


class _FakeClient:
    def __init__(self, outcomes):
        self.chat = SimpleNamespace(completions=_FakeCompletions(outcomes))


def _llm(outcomes, **overrides):
    llm = GroqLLM(api_key="test", **overrides)
    llm.groq_client = _FakeClient(outcomes)
    return llm


class TestGroqLLM:
    def test_retries_empty_with_low_reasoning_and_more_tokens(self):
        llm = _llm(
            [("", "length"), ("Hello there", "stop")],
            model_name="openai/gpt-oss-120b",
            max_completion_tokens=1024,
            reasoning_effort="medium",
        )
        assert llm.invoke("hello") == "Hello there"
        assert len(llm.groq_client.chat.completions.calls) == 2
        first, second = llm.groq_client.chat.completions.calls
        assert first["reasoning_effort"] == "medium"
        assert first["max_completion_tokens"] == 1024
        assert second["reasoning_effort"] == "low"
        assert second["max_completion_tokens"] == 2048

    def test_raises_on_api_error_without_retry(self):
        llm = _llm([RuntimeError("401 invalid api key")], model_name="openai/gpt-oss-120b")
        with pytest.raises(LLMError):
            llm.invoke("hello")
        assert len(llm.groq_client.chat.completions.calls) == 1

    def test_raises_when_empty_on_every_attempt(self):
        llm = _llm(
            [("", "length"), ("", "stop")],
            model_name="openai/gpt-oss-120b",
        )
        with pytest.raises(LLMError):
            llm.invoke("hello")

    def test_non_reasoning_model_omits_effort_and_uses_max_tokens(self):
        llm = _llm(
            [("Hi", "stop")],
            model_name="llama-3.1-8b-instant",
            max_completion_tokens=1024,
            reasoning_effort=None,
        )
        assert llm.invoke("hi") == "Hi"
        call = llm.groq_client.chat.completions.calls[0]
        assert "reasoning_effort" not in call
        assert "max_completion_tokens" not in call
        assert call["max_tokens"] == 1024


class TestCasualRouting:
    def test_is_casual(self):
        q = QueryUnderstandingService()
        assert q.is_casual("hello") is True
        assert q.is_casual("Hi there!") is True
        assert q.is_casual("thanks!") is True
        assert q.is_casual("hello, what is bail?") is False
        assert q.is_casual("what is bail?") is False
        assert q.is_casual("this is a test") is False

    def test_rag_answers_greeting_without_retrieval(self):
        class FakeLLM:
            def __init__(self, reply):
                self.reply = reply

            def generate_response(self, prompt):
                return self.reply

        rag = RAGChainService(FakeLLM("Hello! How can I help?"), object())
        rag._chat_history = []
        result = rag.query_with_grounding("hello")
        assert result.answer == "Hello! How can I help?"
        assert result.refusal is False
        assert result.sources == []
        assert result.citations == []
        assert rag._chat_history[-1].content == "Hello! How can I help?"

    def test_rag_fallback_when_direct_answer_empty(self):
        class FakeLLM:
            def generate_response(self, prompt):
                return "   "

        rag = RAGChainService(FakeLLM(), object())
        rag._chat_history = []
        result = rag.query_with_grounding("hi")
        assert result.answer == "I'm here to help. Could you tell me a bit more?"
        assert result.refusal is False
