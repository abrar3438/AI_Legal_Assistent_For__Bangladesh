"""LLM service for interacting with Groq API."""

import logging
from typing import Any

from groq import Groq
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseLLM
from langchain_core.outputs import Generation, LLMResult
from pydantic import Field

from ..config.settings import settings
from ..core.exceptions import ConfigurationError, LLMError

logger = logging.getLogger(__name__)


class GroqLLM(BaseLLM):
    """Groq LLM wrapper for LangChain."""

    groq_client: Any = Field(default=None, exclude=True)
    model_name: str = Field(default=settings.GROQ_MODEL)
    max_completion_tokens: int = Field(default=settings.GROQ_MAX_COMPLETION_TOKENS)
    reasoning_effort: str | None = Field(default=settings.GROQ_REASONING_EFFORT)
    temperature: float = Field(default=settings.GROQ_TEMPERATURE)

    def __init__(self, api_key: str | None = None, **kwargs):
        api_key = api_key or settings.GROQ_API_KEY
        if not api_key:
            raise ConfigurationError("GROQ_API_KEY is required but not set")

        groq_client = Groq(api_key=api_key)
        super().__init__(groq_client=groq_client, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "groq"

    def _supports_reasoning(self) -> bool:
        """gpt-oss models expose reasoning_effort; other models do not."""
        return "gpt-oss" in self.model_name.lower()

    def _completion_kwargs(
        self,
        max_tokens: int,
        effort: str | None,
        stop: list[str] | None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature,
        }
        if self._supports_reasoning():
            kwargs["max_completion_tokens"] = max_tokens
            if effort:
                kwargs["reasoning_effort"] = effort
        else:
            # Non-reasoning models still use the deprecated max_tokens alias.
            kwargs["max_tokens"] = max_tokens
        if stop:
            kwargs["stop"] = stop
        return kwargs

    def _create_completion(
        self,
        prompt: str,
        max_tokens: int,
        effort: str | None,
        stop: list[str] | None,
    ):
        messages = [{"role": "user", "content": prompt}]
        return self.groq_client.chat.completions.create(
            messages=messages,
            **self._completion_kwargs(max_tokens, effort, stop),
        )

    def _generate_one(self, prompt: str, stop: list[str] | None = None) -> str:
        attempts: list[tuple[int, str | None]] = [
            (
                self.max_completion_tokens,
                self.reasoning_effort if self._supports_reasoning() else None,
            )
        ]
        if self._supports_reasoning():
            # If the model spent the whole budget on reasoning, retry with less
            # reasoning effort and a larger completion budget.
            attempts.append((min(self.max_completion_tokens * 2, 16384), "low"))

        last_error = "unknown"
        for _max_tokens, effort in attempts:
            try:
                response = self._create_completion(prompt, _max_tokens, effort, stop)
                choice = response.choices[0]
                content = (choice.message.content or "").strip()
                if content:
                    return content
                last_error = (
                    "empty content "
                    f"(finish_reason={getattr(choice, 'finish_reason', 'unknown')})"
                )
            except Exception as e:
                # Do not retry auth/parameter errors; surface them immediately.
                raise LLMError(f"Groq API call failed: {e}") from e

        raise LLMError(f"Groq returned empty content: {last_error}")

    def _generate(
        self,
        prompts: list[str],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate responses for multiple prompts (LangChain 0.3+)."""
        generations = [
            [Generation(text=self._generate_one(prompt, stop))] for prompt in prompts
        ]
        return LLMResult(generations=generations)

    def invoke(self, prompt: str, **kwargs: Any) -> str:
        """Invoke the LLM (LangChain 0.1+ compatible)."""
        result = self._generate([prompt], **kwargs)
        return result.generations[0][0].text

    def generate(
        self,
        prompts: list[str],
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate responses for multiple prompts."""
        return self._generate(prompts, stop=stop, **kwargs)


class LLMService:
    """Service for managing LLM interactions."""

    def __init__(self, api_key: str | None = None):
        self.llm = GroqLLM(api_key=api_key)
        logger.info(f"Initialized LLM service with model: {settings.GROQ_MODEL}")

    def generate_response(self, prompt: str) -> str:
        """Generate a response from the LLM."""
        try:
            return self.llm.invoke(prompt)
        except Exception as e:
            logger.error(f"Failed to generate response: {e}")
            raise LLMError(f"Failed to generate response: {e}") from e

    def get_llm(self) -> GroqLLM:
        """Get the underlying LLM instance."""
        return self.llm
