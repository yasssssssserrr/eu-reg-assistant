"""Minimal provider interface for local Ollama and optional OpenAI-compatible APIs."""

from __future__ import annotations

import contextlib
import time
from typing import Any, Protocol

import httpx
from pydantic import BaseModel

from eu_reg_assistant.config import Settings

# Approximate per-1M-token USD pricing for optional hosted models (local Ollama is always $0.00).
# Unlisted paid models fall back to a conservative upper bound so the daily cap cannot be bypassed.
OPENAI_PRICE_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-hydrogen": (1.50, 7.50),
}
FALLBACK_PAID_PRICE_PER_1M: tuple[float, float] = (5.00, 15.00)
_RETRYABLE_STATUS_CODES = {429, 503}


class LLMResponse(BaseModel):
    """Raw structured response plus token usage, cost, and latency."""

    content: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    latency_ms: float


class LLMProvider(Protocol):
    """Minimal protocol implemented by all LLM backends."""

    provider_name: str
    model_name: str

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> LLMResponse: ...

    def close(self) -> None: ...


class OllamaProvider:
    """Local Ollama provider using /api/chat native JSON Schema structured outputs ($0 cost)."""

    provider_name = "ollama"

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:7b",
        timeout_seconds: float = 90.0,
        num_ctx: int = 8192,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.timeout_seconds = timeout_seconds
        self.num_ctx = num_ctx
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout_seconds)

    def close(self) -> None:
        """Close the underlying HTTP connection pool if owned by this provider."""
        if self._owns_client:
            self._client.close()

    def unload(self) -> None:
        """Ask Ollama to immediately evict this model from GPU VRAM."""
        with contextlib.suppress(httpx.HTTPError):
            self._client.post(
                f"{self.base_url}/api/chat",
                json={"model": self.model_name, "messages": [], "keep_alive": 0},
                timeout=15.0,
            )

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        payload = {
            "model": self.model_name,
            "stream": False,
            "format": json_schema,
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = self._client.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        message = data.get("message") or {}
        content = str(message.get("content") or "")
        prompt_tokens = int(data.get("prompt_eval_count", 0))
        completion_tokens = int(data.get("eval_count", 0))
        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=0.0,
            latency_ms=round(elapsed_ms, 2),
        )


class OpenAICompatibleProvider:
    """Optional hosted OpenAI-compatible Chat Completions provider with JSON schema output."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        max_retry_delay_seconds: float = 5.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set when LLM_PROVIDER=openai")
        self.api_key = api_key
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.max_retry_delay_seconds = max(0.0, max_retry_delay_seconds)
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout_seconds)

    def close(self) -> None:
        """Close the underlying HTTP connection pool if owned by this provider."""
        if self._owns_client:
            self._client.close()

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        payload = {
            "model": self.model_name,
            "temperature": temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "grounded_eu_regulation_answer",
                    "schema": json_schema,
                },
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp: httpx.Response | None = None
        for attempt in range(self.max_retries + 1):
            resp = self._client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
                timeout=self.timeout_seconds,
            )
            if resp.status_code not in _RETRYABLE_STATUS_CODES or attempt == self.max_retries:
                break
            retry_after = resp.headers.get("Retry-After", "")
            if retry_after.replace(".", "", 1).isdigit():
                delay = float(retry_after) + 1.0
            elif resp.status_code == 429:
                delay = 20.0 * (attempt + 1)
            else:
                delay = 2.0 * (2**attempt)
            time.sleep(min(delay, self.max_retry_delay_seconds))
        assert resp is not None
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        choices = data.get("choices") or []
        raw_content = choices[0].get("message", {}).get("content") if choices else None
        content = str(raw_content) if raw_content is not None else ""
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        in_price, out_price = OPENAI_PRICE_PER_1M.get(self.model_name, FALLBACK_PAID_PRICE_PER_1M)
        cost = (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0
        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=round(cost, 6),
            latency_ms=round(elapsed_ms, 2),
        )


def build_provider(settings: Settings) -> LLMProvider:
    """Construct the configured LLMProvider from application settings."""
    if settings.llm_provider == "ollama":
        return OllamaProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return OpenAICompatibleProvider(
        api_key=settings.openai_api_key or "",
        model=settings.openai_model,
        base_url=settings.openai_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
    )
