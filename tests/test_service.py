import asyncio
import json
import unittest
import httpx
from fastapi.testclient import TestClient
from guardmyteen_ai.api import create_app
from guardmyteen_ai.contracts import AnalysisRequest, Decision
from guardmyteen_ai.engine import AnalysisEngine, model_input_json
from guardmyteen_ai.providers.openai import Completion, OpenAIProvider, ProviderError


def message(i):
    return {"id": f"M{i+1}", "date": "2026-12-18", "time": "12:00", "sender": "P1", "text": "synthetic"}


def payload(channel="private", n=0):
    return {"request_id": "r1", "context": {"chat_type": channel, "monitored_child_name": "Noa", "local_datetime": "2026-12-18T12:00:00"},
            "latest_messages": [message(100)], "previous_messages": [message(i) for i in range(n)]}


class Stub:
    def __init__(self, ids=None, positive=True):
        self.ids = ids if ids is not None else ["M101"]
        self.positive = positive
        self.prompt = ""

    async def complete(self, *, prompt, data):
        self.prompt = prompt
        return Completion(Decision(parent_should_know=self.positive, reason="test",
                                   evidence_message_ids=self.ids), "test-model", 10, 5)


class ServiceTests(unittest.TestCase):
    def test_routing_and_limits(self):
        stub = Stub()
        with TestClient(create_app(AnalysisEngine(stub), "secret")) as client:
            for channel, limit in [("private", 5), ("group", 10), ("newsletter", 0)]:
                response = client.post("/v1/analyze", json=payload(channel, limit),
                                       headers={"Authorization": "Bearer secret"})
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.json()["analyzer_version"].startswith(channel))
                self.assertIn(channel, stub.prompt)
                response = client.post("/v1/analyze", json=payload(channel, limit + 1),
                                       headers={"Authorization": "Bearer secret"})
                self.assertEqual(response.status_code, 422)
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.post("/v1/analyze", json=payload()).status_code, 401)

    def test_invalid_evidence_is_not_negative(self):
        with TestClient(create_app(AnalysisEngine(Stub(["missing"])), "secret")) as client:
            result = client.post("/v1/analyze", json=payload(),
                                 headers={"Authorization": "Bearer secret"})
            self.assertEqual(result.status_code, 502)
            self.assertNotIn("missing", result.text)

    def test_evidence_contract(self):
        for ids, positive, expected in [([], True, 502), (["M1"], True, 502),
                                        (["M101", "M101"], True, 502),
                                        (["M1"], False, 200), ([], False, 200)]:
            with TestClient(create_app(AnalysisEngine(Stub(ids, positive)), "secret")) as client:
                result = client.post("/v1/analyze", json=payload(n=1),
                                     headers={"Authorization": "Bearer secret"})
                self.assertEqual(result.status_code, expected)

    def test_contact_contract(self):
        data = payload()
        data["context"]["is_saved_contact"] = True
        with TestClient(create_app(AnalysisEngine(Stub()), "secret")) as client:
            self.assertEqual(client.post("/v1/analyze", json=data, headers={"Authorization": "Bearer secret"}).status_code, 422)
            data["context"]["chat_name"] = "Daniel"
            self.assertEqual(client.post("/v1/analyze", json=data, headers={"Authorization": "Bearer secret"}).status_code, 200)
            data["context"]["chat_type"] = "group"
            self.assertEqual(client.post("/v1/analyze", json=data, headers={"Authorization": "Bearer secret"}).status_code, 422)

    def test_short_ids_and_child_identity(self):
        cases = []
        invalid = payload()
        invalid["latest_messages"][0]["sender"] = "Sam"
        cases.append(invalid)
        invalid = payload()
        invalid["latest_messages"][0]["id"] = "long-uuid"
        cases.append(invalid)
        invalid = payload()
        invalid["context"].pop("monitored_child_name")
        cases.append(invalid)
        invalid = payload(n=1)
        invalid["latest_messages"][0]["monitored_child"] = True  # legacy field must fail
        cases.append(invalid)
        with TestClient(create_app(AnalysisEngine(Stub()), "secret")) as client:
            for data in cases:
                response = client.post("/v1/analyze", json=data,
                                       headers={"Authorization": "Bearer secret"})
                self.assertEqual(response.status_code, 422)

    def test_reserved_monitored_child_sender(self):
        data = payload(n=1)
        data["latest_messages"][0]["sender"] = "monitored_child"
        stub = Stub()
        with TestClient(create_app(AnalysisEngine(stub), "secret")) as client:
            response = client.post("/v1/analyze", json=data,
                                   headers={"Authorization": "Bearer secret"})
            self.assertEqual(response.status_code, 200)
        self.assertIn("Noa (monitored child)", model_input_json(AnalysisRequest.model_validate(data)))
        request = AnalysisRequest.model_validate(data)
        self.assertEqual(request.latest_messages[0].sender, "monitored_child")
        self.assertNotIn("monitored_child", request.latest_messages[0].model_dump())

    def test_model_representation_preserves_name_and_identity(self):
        data = payload("group", n=2)
        data["context"]["monitored_child_name"] = "מיקה"
        data["previous_messages"][0]["sender"] = "monitored_child"
        data["previous_messages"][1]["text"] = "מיקה"
        data["latest_messages"][0]["sender"] = "monitored_child"
        request = AnalysisRequest.model_validate(data)
        rendered = json.loads(model_input_json(request))
        self.assertEqual(rendered["context"]["monitored_child_name"], "מיקה")
        self.assertEqual(rendered["previous_messages"][0]["sender"], "מיקה (monitored child)")
        self.assertEqual(rendered["previous_messages"][1], data["previous_messages"][1])
        self.assertEqual(rendered["latest_messages"][0]["sender"], "מיקה (monitored child)")
        self.assertEqual(request.latest_messages[0].sender, "monitored_child")
        self.assertEqual(rendered["latest_messages"][0]["id"], request.latest_messages[0].id)
        self.assertNotIn("request_id", rendered)

    def test_duplicate_ids_rejected(self):
        data = payload()
        data["previous_messages"] = data["latest_messages"]
        with TestClient(create_app(AnalysisEngine(Stub()), "secret")) as client:
            result = client.post("/v1/analyze", json=data,
                                 headers={"Authorization": "Bearer secret"})
            self.assertEqual(result.status_code, 422)
            self.assertNotIn("synthetic", result.text)


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_payload_and_parse(self):
        def handler(request):
            self.assertEqual(request.url.path, "/v1/responses")
            body = json.loads(request.content)
            self.assertFalse(body["store"])
            self.assertEqual(json.loads(body["input"])["latest_messages"][0]["sender"], "Noa (monitored child)")
            self.assertTrue(body["text"]["format"]["strict"])
            self.assertEqual(set(body["text"]["format"]["schema"]["properties"]), {"parent_should_know", "reason", "evidence_message_ids"})
            return httpx.Response(200, json={
                "status": "completed", "model": "test-model",
                "usage": {"input_tokens": 12, "output_tokens": 7},
                "output": [{"type": "message", "content": [{"type": "output_text",
                    "text": '{"parent_should_know":false,"reason":"none","evidence_message_ids":[]}'}]}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            engine = AnalysisEngine(OpenAIProvider(client, api_key="fake", model="test-model"))
            data = payload()
            data["latest_messages"][0]["sender"] = "monitored_child"
            result = await engine.analyze(AnalysisRequest.model_validate(data))
            self.assertFalse(result.decision.parent_should_know)
            self.assertEqual(result.input_tokens, 12)

    async def test_schema_has_no_category(self):
        def handler(request):
            body = json.loads(request.content)
            schema = body["text"]["format"]["schema"]
            self.assertEqual(set(schema["properties"]),
                             {"parent_should_know", "reason", "evidence_message_ids"})
            self.assertNotIn("category", schema["required"])
            return httpx.Response(200, json={
                "status": "completed", "model": "test-model",
                "output": [{"type": "message", "content": [{"type": "output_text",
                    "text": '{"parent_should_know":true,"reason":"test","evidence_message_ids":["M1"]}'}]}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAIProvider(client, api_key="fake", model="test-model")
            result = await provider.complete(prompt="test", data="{}")
            self.assertTrue(result.decision.parent_should_know)
            self.assertNotIn("category", result.decision.model_dump())

    async def test_refusal_fails(self):
        def handler(request):
            return httpx.Response(200, json={"status": "completed", "output": [
                {"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAIProvider(client, api_key="fake", model="test-model")
            with self.assertRaises(ProviderError):
                await provider.complete(prompt="test", data="test")

    async def test_concurrency_bound(self):
        class CountingStub(Stub):
            active = 0
            peak = 0
            async def complete(self, **kwargs):
                self.active += 1
                self.peak = max(self.peak, self.active)
                try:
                    await asyncio.sleep(0.01)
                    return await super().complete(**kwargs)
                finally:
                    self.active -= 1
        provider = CountingStub()
        engine = AnalysisEngine(provider, max_concurrency=2)
        await asyncio.gather(*(engine.analyze(AnalysisRequest.model_validate(payload()))
                               for _ in range(10)))
        self.assertEqual(provider.peak, 2)
