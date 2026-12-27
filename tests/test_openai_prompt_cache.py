"""Production Responses request shape and cache telemetry; no live API calls."""
import json
import unittest

import httpx
from pydantic import BaseModel

from guardmyteen_ai.providers.openai import OpenAIProvider


class Answer(BaseModel):
    answer: bool


class PromptCacheTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, *, caching, details, disable_automatic_cache=False):
        requests = []

        async def handler(request):
            requests.append(json.loads(request.content))
            usage = {"input_tokens": 1500, "output_tokens": 20}
            if details is not None:
                usage["input_tokens_details"] = details
            return httpx.Response(200, json={
                "status": "completed", "model": "test-model", "usage": usage,
                "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": '{"answer":true}'},
                ]}],
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAIProvider(client, api_key="test-key", model="test-model",
                                      prompt_caching=caching,
                                      disable_automatic_cache=disable_automatic_cache)
            result = await provider.complete_structured(
                prompt="Static developer instructions",
                data='{"latest_messages":["fictional"]}',
                decision_type=Answer, schema_name="test_schema",
            )
        return requests[0], result

    async def test_default_is_byte_shape_compatible_and_reports_cache(self):
        request, result = await self.call(caching=False, details={
            "cached_tokens": 1024, "cache_write_tokens": 0,
        })
        self.assertEqual(set(request), {"model", "store", "instructions", "input", "text"})
        self.assertEqual(request["instructions"], "Static developer instructions")
        self.assertEqual(request["input"], '{"latest_messages":["fictional"]}')
        self.assertFalse(request["store"])
        self.assertEqual(result.cached_input_tokens, 1024)
        self.assertEqual(result.cache_write_tokens, 0)
        self.assertTrue(result.decision.answer)

    async def test_explicit_static_prefix_preserves_payload_and_schema(self):
        original, _ = await self.call(caching=False, details=None)
        request, result = await self.call(caching=True, details={
            "cached_tokens": 0, "cache_write_tokens": 1024,
        })
        self.assertEqual(request["prompt_cache_options"], {"mode": "explicit"})
        self.assertNotIn("instructions", request)
        self.assertEqual(request["input"], [
            {"role": "developer", "content": [{
                "type": "input_text", "text": original["instructions"],
                "prompt_cache_breakpoint": {"mode": "explicit"},
            }]},
            {"role": "user", "content": [
                {"type": "input_text", "text": original["input"]},
            ]},
        ])
        self.assertEqual(request["text"], original["text"])
        self.assertFalse(request["store"])
        self.assertEqual(result.cached_input_tokens, 0)
        self.assertEqual(result.cache_write_tokens, 1024)

    async def test_missing_and_invalid_telemetry_are_not_zero(self):
        for details in (None, {}, {"cached_tokens": -1, "cache_write_tokens": True}):
            _, result = await self.call(caching=False, details=details)
            self.assertIsNone(result.cached_input_tokens)
            self.assertIsNone(result.cache_write_tokens)

    async def test_no_write_differs_only_by_explicit_mode(self):
        original, _ = await self.call(caching=False, details=None)
        candidate, result = await self.call(
            caching=False, disable_automatic_cache=True,
            details={"cached_tokens": 0, "cache_write_tokens": 0},
        )
        self.assertEqual(candidate.pop("prompt_cache_options"), {"mode": "explicit"})
        self.assertEqual(candidate, original)
        self.assertEqual(result.cached_input_tokens, 0)
        self.assertEqual(result.cache_write_tokens, 0)

    async def test_opt_in_static_cache_takes_precedence(self):
        original, _ = await self.call(caching=True, details=None)
        candidate, _ = await self.call(
            caching=True, disable_automatic_cache=True, details=None,
        )
        self.assertEqual(candidate, original)

    async def test_no_write_unknown_telemetry_remains_unknown(self):
        _, result = await self.call(
            caching=False, disable_automatic_cache=True, details=None,
        )
        self.assertIsNone(result.cached_input_tokens)
        self.assertIsNone(result.cache_write_tokens)
