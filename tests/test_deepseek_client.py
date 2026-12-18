import json
import unittest

import httpx

from internal.llm import (
    DeepSeekClient,
    LLMConfigurationError,
    LLMError,
    LLMInvalidResponse,
)


def completion(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


class DeepSeekClientTests(unittest.IsolatedAsyncioTestCase):
    def client(self, handler) -> tuple[DeepSeekClient, httpx.AsyncClient]:
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(http.aclose)
        sdk = DeepSeekClient(
            "test-key",
            base_url="https://llm.test/v1",
            model="deepseek-chat",
            max_retries=1,
            retry_backoff_seconds=0,
            client=http,
        )
        return sdk, http

    async def test_posts_openai_compatible_request_and_parses_fenced_json(self):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                200,
                json=completion(
                    '```json\n{"findings":[{"text":"ok","citations":[]}]}\n```'
                ),
            )

        sdk, _ = self.client(handler)
        result = await sdk.complete_json(system_prompt="system", user_prompt="user")
        self.assertEqual(result["findings"][0]["text"], "ok")
        request = captured[0]
        self.assertEqual(str(request.url), "https://llm.test/v1/chat/completions")
        self.assertEqual(request.headers["authorization"], "Bearer test-key")
        payload = json.loads(request.content)
        self.assertEqual(payload["model"], "deepseek-chat")
        self.assertEqual(
            payload["messages"][0], {"role": "system", "content": "system"}
        )
        self.assertEqual(payload["messages"][1], {"role": "user", "content": "user"})
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertFalse(payload["stream"])

    async def test_invalid_model_json_raises_invalid_response(self):
        sdk, _ = self.client(
            lambda request: httpx.Response(200, json=completion("not json"))
        )
        with self.assertRaises(LLMInvalidResponse) as failure:
            await sdk.complete_json(system_prompt="s", user_prompt="u")
        self.assertEqual(failure.exception.code, "LLM_INVALID_JSON")

    async def test_retries_transient_server_error_then_succeeds(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(500, json={"error": "temporary"})
            return httpx.Response(200, json=completion('{"findings":[]}'))

        sdk, _ = self.client(handler)
        result = await sdk.complete_json(system_prompt="s", user_prompt="u")
        self.assertEqual(result, {"findings": []})
        self.assertEqual(calls, 2)

    async def test_auth_error_is_not_retried(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(401, json={"error": "bad key"})

        sdk, _ = self.client(handler)
        with self.assertRaises(LLMError) as failure:
            await sdk.complete_json(system_prompt="s", user_prompt="u")
        self.assertEqual(failure.exception.code, "LLM_AUTH_ERROR")
        self.assertFalse(failure.exception.retryable)
        self.assertEqual(calls, 1)

    async def test_missing_key_is_rejected_before_any_request(self):
        with self.assertRaises(LLMConfigurationError) as failure:
            DeepSeekClient("   ")
        self.assertEqual(failure.exception.code, "LLM_API_KEY_MISSING")


if __name__ == "__main__":
    unittest.main()
