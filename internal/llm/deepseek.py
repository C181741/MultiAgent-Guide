"""DeepSeek OpenAI-compatible chat client with JSON-object validation."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Self

import httpx


class LLMError(RuntimeError):
    """A model call failed."""

    def __init__(
        self, message: str, *, code: str = "LLM_ERROR", retryable: bool = False
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class LLMConfigurationError(LLMError):
    """The client is missing required configuration such as an API key."""


class LLMInvalidResponse(LLMError):
    """The model response was not the requested JSON object."""


class DeepSeekClient:
    """Small async client for ``POST {base_url}/chat/completions``."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        retry_backoff_seconds: float = 0.5,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise LLMConfigurationError(
                "A DeepSeek API key is required", code="LLM_API_KEY_MISSING"
            )
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._retry_backoff = max(0.0, retry_backoff_seconds)
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    async def complete_json(
        self, *, system_prompt: str, user_prompt: str
    ) -> dict[str, Any]:
        """Call the model and return one parsed JSON object.

        HTTP transport errors, 429 and 5xx responses are retried up to
        ``max_retries`` times.  Invalid JSON is raised as
        :class:`LLMInvalidResponse` so the agent can decide whether to ask the
        model again with corrective feedback.
        """

        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/chat/completions"
        last_error: LLMError | None = None

        for attempt in range(self._max_retries + 1):
            try:
                response = await self._ensure_client().post(
                    url, headers=headers, json=payload
                )
            except httpx.TimeoutException as exc:
                last_error = LLMError(
                    "DeepSeek API request timed out",
                    code="LLM_TIMEOUT",
                    retryable=True,
                )
                last_error.__cause__ = exc
            except httpx.HTTPError as exc:
                last_error = LLMError(
                    "DeepSeek API transport failed",
                    code="LLM_TRANSPORT_ERROR",
                    retryable=True,
                )
                last_error.__cause__ = exc
            else:
                if response.status_code < 400:
                    return self._parse_response(response)
                last_error = self._http_error(response)
                if not last_error.retryable:
                    raise last_error

            if attempt < self._max_retries:
                await asyncio.sleep(self._retry_backoff * (2**attempt))

        assert last_error is not None
        raise last_error

    @staticmethod
    def _http_error(response: httpx.Response) -> LLMError:
        status = response.status_code
        if status in {401, 403}:
            return LLMError(
                f"DeepSeek API rejected the credentials (HTTP {status})",
                code="LLM_AUTH_ERROR",
            )
        if status == 429:
            return LLMError(
                "DeepSeek API rate limit exceeded (HTTP 429)",
                code="LLM_RATE_LIMITED",
                retryable=True,
            )
        if status >= 500:
            return LLMError(
                f"DeepSeek API is temporarily unavailable (HTTP {status})",
                code="LLM_UNAVAILABLE",
                retryable=True,
            )
        return LLMError(
            f"DeepSeek API request failed (HTTP {status})",
            code="LLM_REQUEST_FAILED",
        )

    def _parse_response(self, response: httpx.Response) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError as exc:
            raise LLMInvalidResponse(
                "DeepSeek API response was not valid JSON",
                code="LLM_INVALID_RESPONSE",
                retryable=True,
            ) from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            raise LLMInvalidResponse(
                "DeepSeek API response did not contain a choice",
                code="LLM_INVALID_RESPONSE",
                retryable=True,
            )
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMInvalidResponse(
                "DeepSeek API returned empty message content",
                code="LLM_INVALID_RESPONSE",
                retryable=True,
            )
        return self.parse_json_object(content)

    @staticmethod
    def parse_json_object(content: str) -> dict[str, Any]:
        """Extract one JSON object from plain text, optionally fenced in ```."""

        text = content.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].strip().startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        candidates = [text]
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidates.append(text[first_brace : last_brace + 1])

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                raise LLMInvalidResponse(
                    "Model output must be one JSON object",
                    code="LLM_INVALID_JSON",
                    retryable=True,
                )
            return parsed

        raise LLMInvalidResponse(
            "Model output did not contain a valid JSON object",
            code="LLM_INVALID_JSON",
            retryable=True,
        )
