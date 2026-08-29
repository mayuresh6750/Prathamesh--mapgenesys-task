"""
src/llm_client.py

Unified LLM client abstraction for the Mini Agentic AI Platform.

Provides a common async interface (BaseLLMClient) with three concrete implementations:
  - GroqLLMClient   — primary provider, uses Groq LPU for fast inference (free tier)
  - OpenAILLMClient — optional fallback, uses OpenAI chat completions
  - MockLLMClient   — deterministic canned responses for CI/testing (no API key needed)

The factory function get_llm_client() selects the implementation based on settings.

Usage::

    from src.llm_client import get_llm_client
    from src.config import settings

    client = get_llm_client(settings)
    response = await client.complete(system="You are helpful.", user="What is 2+2?")
    print(response.content)     # "4"
    print(response.input_tokens)
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import structlog
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from src.config import Settings

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_GROQ_MODEL: str = "openai/gpt-oss-20b"
DEFAULT_OPENAI_MODEL: str = "gpt-4o"
LLM_TEMPERATURE: float = 0.1  # Low temperature for deterministic structured output


# ---------------------------------------------------------------------------
# Response model
# ---------------------------------------------------------------------------


class LLMResponse(BaseModel):
    """Structured response from any LLM provider.

    Using a Pydantic model (not a raw dict) ensures every caller gets the same
    fields regardless of which provider is active. Token counts are always
    populated — for MockLLMClient, they are set to sensible synthetic values.
    """

    content: str = Field(
        description="The LLM-generated text content.",
    )
    model: str = Field(
        description="Identifier of the model that produced this response.",
    )
    input_tokens: int = Field(
        ge=0,
        description="Number of tokens in the prompt (input).",
    )
    output_tokens: int = Field(
        ge=0,
        description="Number of tokens in the completion (output).",
    )
    latency_ms: float = Field(
        ge=0.0,
        description="Wall-clock time from request dispatch to response received, in milliseconds.",
    )


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------


class BaseLLMClient(ABC):
    """Abstract async LLM client interface.

    All concrete implementations must be drop-in replaceable.
    The only public method is complete().
    """

    @abstractmethod
    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 1_000,
    ) -> LLMResponse:
        """Send a chat completion request and return a structured response.

        Args:
            system:     System instruction / persona for the model.
            user:       User / task-specific prompt.
            max_tokens: Maximum tokens to generate in the response.

        Returns:
            LLMResponse with content, model, token counts, and latency.

        Raises:
            RuntimeError: On API errors after provider-level retries are exhausted.
        """
        ...


# ---------------------------------------------------------------------------
# Groq implementation — primary provider
# ---------------------------------------------------------------------------


class GroqLLMClient(BaseLLMClient):
    """Groq LPU-backed LLM client — primary provider for the platform.

    Uses the official ``groq`` Python SDK with AsyncGroq for non-blocking calls.
    Groq's LPU hardware delivers extremely low latency (typically < 1 second for
    llama-3.3-70b-versatile), making it ideal for multi-step agentic workflows.

    Free tier API key available at: https://console.groq.com
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GROQ_MODEL,
    ) -> None:
        """Initialise the Groq client.

        Args:
            api_key: Groq API key (GROQ_API_KEY env var).
            model:   Groq model identifier. Default: llama-3.3-70b-versatile.
        """
        import groq

        self._client = groq.AsyncGroq(api_key=api_key)
        self.model = model
        self._log = logger.bind(provider="groq", model=model)

    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 1_000,
    ) -> LLMResponse:
        """Send a completion request via Groq's chat completions API.

        Args:
            system:     System instruction.
            user:       User prompt.
            max_tokens: Max tokens for the completion.

        Returns:
            LLMResponse populated from the Groq API response.
        """
        t0 = time.monotonic()
        self._log.debug("groq_request", max_tokens=max_tokens)

        response = await self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=LLM_TEMPERATURE,
            response_format={"type": "json_object"},
        )

        latency_ms = (time.monotonic() - t0) * 1_000
        content = response.choices[0].message.content or ""
        usage = response.usage

        self._log.info(
            "groq_response",
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            latency_ms=round(latency_ms, 2),
        )

        return LLMResponse(
            content=content,
            model=self.model,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            latency_ms=round(latency_ms, 2),
        )


# ---------------------------------------------------------------------------
# OpenAI implementation — optional fallback
# ---------------------------------------------------------------------------


class OpenAILLMClient(BaseLLMClient):
    """OpenAI chat completions client — optional fallback provider.

    Activate by setting LLM_PROVIDER=openai and providing OPENAI_API_KEY.
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_OPENAI_MODEL,
    ) -> None:
        """Initialise the OpenAI async client.

        Args:
            api_key: OpenAI API key (OPENAI_API_KEY env var).
            model:   Model identifier. Default: gpt-4o.
        """
        import openai

        self._client = openai.AsyncOpenAI(api_key=api_key)
        self.model = model
        self._log = logger.bind(provider="openai", model=model)

    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 1_000,
    ) -> LLMResponse:
        """Send a completion request via OpenAI's chat completions API.

        Args:
            system:     System instruction.
            user:       User prompt.
            max_tokens: Max tokens for the completion.

        Returns:
            LLMResponse populated from the OpenAI API response.
        """
        t0 = time.monotonic()
        self._log.debug("openai_request", max_tokens=max_tokens)

        response = await self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=LLM_TEMPERATURE,
            response_format={"type": "json_object"},
        )

        latency_ms = (time.monotonic() - t0) * 1_000
        content = response.choices[0].message.content or ""
        usage = response.usage

        self._log.info(
            "openai_response",
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            latency_ms=round(latency_ms, 2),
        )

        return LLMResponse(
            content=content,
            model=self.model,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            latency_ms=round(latency_ms, 2),
        )


# ---------------------------------------------------------------------------
# Gemini implementation
# ---------------------------------------------------------------------------


class GeminiLLMClient(BaseLLMClient):
    """Gemini chat completions client.

    Activate by setting LLM_PROVIDER=gemini and providing GEMINI_API_KEY.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-1.5-flash",
    ) -> None:
        """Initialise the Gemini async client using OpenAI compatible endpoint."""
        import openai

        self._client = openai.AsyncOpenAI(
            api_key=api_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        )
        self.model = model
        self._log = logger.bind(provider="gemini", model=model)

    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 1_000,
    ) -> LLMResponse:
        """Send a completion request via Gemini's OpenAI compatible API."""
        t0 = time.monotonic()
        self._log.debug("gemini_request", max_tokens=max_tokens)

        response = await self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=LLM_TEMPERATURE,
            response_format={"type": "json_object"},
        )

        latency_ms = (time.monotonic() - t0) * 1_000
        content = response.choices[0].message.content or ""
        usage = response.usage

        self._log.info(
            "gemini_response",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_ms=round(latency_ms, 2),
        )

        return LLMResponse(
            content=content,
            model=self.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_ms=round(latency_ms, 2),
        )


# ---------------------------------------------------------------------------
# Mock implementation — for CI / testing
# ---------------------------------------------------------------------------

# Pre-canned responses keyed by keyword substrings found in the user prompt.
# The MockLLMClient scans the user prompt for the first matching keyword and
# returns the associated canned response. Used so tests never need a real API key.
CANNED_RESPONSES: dict[str, str] = {
    "plan": (
        '{"action": "investigate", "target": "payment-service", '
        '"hypothesis": "DB connection pool exhaustion", '
        '"evidence_sources": ["logs/payment-service.log", "metrics/db-proxy.json"]}'
    ),
    "investigate": (
        '{"root_cause": "DB connection pool exhaustion on db-proxy", '
        '"confidence": 0.92, '
        '"supporting_evidence": ["pool_active=98/100 in db-proxy logs", '
        '"error_rate spike at minute 17 matches pool exhaustion at minute 14"], '
        '"recommended_runbook": "db-connection-pool-reset"}'
    ),
    "remediat": (
        '{"action": "pool_reset", "target_service": "db-proxy", '
        '"runbook": "db-connection-pool-reset", '
        '"expected_recovery_sec": 15, '
        '"rollback_plan": "pool self-heals on client reconnect"}'
    ),
    "verif": (
        '{"verdict": "APPROVED", '
        '"checks": {"cross_env": "PASS", "blast_radius": "WARN", '
        '"autonomy_tier": "PASS", "rollback_present": "PASS"}, '
        '"explanation": "Pool reset is the correct action. Blast radius is 3 (at limit)."}'
    ),
    "blast_radius": (
        '{"affected_services": ["payment-service", "auth-service", "api-gateway"], '
        '"total": 3, "exceeds_limit": false}'
    ),
    "default": ('{"status": "ok", "message": "Mock response for unmatched prompt"}'),
}


class MockLLMClient(BaseLLMClient):
    """Deterministic mock LLM client for CI and unit testing.

    Matches keywords in the user prompt to pre-canned JSON responses.
    Returns immediately with zero latency and synthetic token counts.
    This ensures the test suite never requires a real API key.

    Usage::

        client = MockLLMClient(responses=CANNED_RESPONSES)
        response = await client.complete(system="...", user="plan the incident response")
        # response.content == '{"action": "investigate", ...}'
    """

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        """Initialise the mock client.

        Args:
            responses: Optional keyword→response mapping. Defaults to CANNED_RESPONSES.
        """
        self._responses = responses if responses is not None else CANNED_RESPONSES
        self.model = "mock-llm-v1"
        self._log = logger.bind(provider="mock")

    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 1_000,
    ) -> LLMResponse:
        """Return a canned response based on keyword matching in the user prompt.

        Scans user prompt (case-insensitive) for each key in self._responses in
        insertion order. Returns the first match. Falls back to "default".

        Args:
            system:     Ignored (mock).
            user:       Scanned for keyword matches.
            max_tokens: Ignored (mock).

        Returns:
            LLMResponse with canned content and synthetic token counts.
        """
        user_lower = user.lower()
        content = self._responses.get("default", '{"status": "ok"}')

        for keyword, canned in self._responses.items():
            if keyword != "default" and keyword in user_lower:
                content = canned
                break

        synthetic_input_tokens = len(system.split()) + len(user.split())
        synthetic_output_tokens = len(content.split())

        self._log.debug(
            "mock_response",
            user_preview=user[:80],
            matched_keyword=next(
                (k for k in self._responses if k != "default" and k in user_lower),
                "default",
            ),
        )

        return LLMResponse(
            content=content,
            model=self.model,
            input_tokens=synthetic_input_tokens,
            output_tokens=synthetic_output_tokens,
            latency_ms=0.0,
        )


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------


def get_llm_client(config: Settings) -> BaseLLMClient:
    """Instantiate and return the appropriate LLM client based on config.

    Reads LLM_PROVIDER from config to select the backend. Validates that the
    required API key is set for non-mock providers.

    Args:
        config: The application Settings singleton (from src.config).

    Returns:
        A concrete BaseLLMClient implementation.

    Raises:
        ValueError: If an unknown provider is configured.
        RuntimeError: If a required API key is missing for the selected provider.
    """
    provider = config.llm_provider

    if provider == "groq":
        if not config.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is required when LLM_PROVIDER=groq. "
                "Get a free key at https://console.groq.com and add it to .env"
            )
        logger.info("llm_client_init", provider="groq", model=config.llm_model)
        return GroqLLMClient(api_key=config.groq_api_key, model=config.llm_model)

    elif provider == "openai":
        if not config.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        logger.info("llm_client_init", provider="openai", model=config.llm_model)
        return OpenAILLMClient(api_key=config.openai_api_key, model=config.llm_model)

    elif provider == "gemini":
        if not config.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        logger.info("llm_client_init", provider="gemini", model=config.llm_model)
        return GeminiLLMClient(api_key=config.gemini_api_key, model=config.llm_model)

    elif provider == "mock":
        logger.info("llm_client_init", provider="mock", model="mock-llm-v1")
        return MockLLMClient(responses=CANNED_RESPONSES)

    else:
        raise ValueError(
            f"Unknown LLM provider: {provider!r}. "
            "Valid options: 'groq' | 'openai' | 'gemini' | 'mock'"
        )
