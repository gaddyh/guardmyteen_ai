import asyncio
import json
import unittest

from guardmyteen_ai.newsletter_v2 import prompts
from guardmyteen_ai.newsletter_v2.contracts import (
    BatchDecision, NewsletterV2Request, PostDecision,
)
from guardmyteen_ai.newsletter_v2.runtime import (
    CONTRACT_PREFIX, NewsletterV2Engine, model_input_json, validate_decisions,
)
from guardmyteen_ai.providers.openai import Completion, ProviderError


def post(post_id="M1", text="hello", links=None, media=None):
    return {
        "post_id": post_id, "published_at": "2026-12-23T12:00:00+02:00",
        "original_text": text, "caption": None,
        "media_evidence": media or [], "links": links or [],
    }


def two_post_request():
    return NewsletterV2Request.model_validate({"request_id": "r1", "posts": [
        post("M1", "benign"),
        post("M2", "offer", links=[{
            "ref": "M2:L1", "url": "https://fixtures.test/x",
            "inspection": {"inspection_status": "awaiting_retry", "retryable": True},
        }]),
    ]})


def decision(post_id, *, psk=False, categories=None, severity="none",
             refs=None, reasoning="why"):
    return PostDecision.model_validate({
        "post_id": post_id, "parent_should_know": psk,
        "harm_categories": categories or [], "severity": severity,
        "reasoning": reasoning, "evidence_refs": refs or [],
    })


class StubProvider:
    """Records prompts/data and returns scripted structured completions."""

    def __init__(self, decisions):
        self.decisions = decisions
        self.calls = []

    async def complete_structured(self, *, prompt, data, decision_type, schema_name):
        self.calls.append({"prompt": prompt, "data": data, "schema": schema_name})
        index = min(len(self.calls) - 1, len(self.decisions) - 1)
        return Completion(self.decisions[index], "test-model", 11, 7)

    async def complete(self, *, prompt, data):
        raise NotImplementedError


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_happy_path_attaches_derived_evidence_state(self):
        provider = StubProvider([BatchDecision(results=[
            decision("M1"),
            decision("M2", psk=True, categories=["gambling"], severity="low",
                     refs=["M2"]),
        ])])
        engine = NewsletterV2Engine(provider)
        response = await engine.analyze(two_post_request())
        self.assertEqual(response.analyzer_version, prompts.VERSION_SINGLE)
        self.assertEqual(response.model_calls, 1)
        self.assertEqual([r.post_id for r in response.results], ["M1", "M2"])
        first, second = response.results
        self.assertEqual((first.parent_should_know, first.evidence_status), (False, "sufficient"))
        self.assertEqual(second.parent_should_know, True)
        # The pending link stays pending even though the post alerts on its text;
        # the alert cites only the supplied (visible) evidence.
        self.assertEqual(second.evidence_status, "pending")
        self.assertEqual(second.missing_evidence_refs, ["M2:L1"])
        self.assertTrue(second.retry_recommended)
        self.assertNotIn("request_id", json.loads(provider.calls[0]["data"]))

    async def test_chunking(self):
        class ChunkEchoProvider(StubProvider):
            async def complete_structured(self, *, prompt, data, decision_type, schema_name):
                self.calls.append({"prompt": prompt, "data": data, "schema": schema_name})
                batch = json.loads(data)
                return Completion(BatchDecision(results=[
                    decision(p["post_id"]) for p in batch["posts"]]), "test-model", 11, 7)

        posts = [post(f"M{i+1}", f"p{i+1}") for i in range(3)]
        request = NewsletterV2Request.model_validate({"request_id": "r1", "posts": posts})
        provider = ChunkEchoProvider([])
        engine = NewsletterV2Engine(provider, max_posts_per_call=2)
        response = await engine.analyze(request)
        self.assertEqual(response.model_calls, 2)
        self.assertEqual([p["post_id"] for p in json.loads(provider.calls[0]["data"])["posts"]],
                         ["M1", "M2"])
        self.assertEqual([r.post_id for r in response.results], ["M1", "M2", "M3"])

    async def test_contract_violations_are_operational_errors(self):
        violations = [
            BatchDecision(results=[decision("M1")]),  # missing post
            BatchDecision(results=[decision("M1"), decision("M1")]),  # duplicate post
            BatchDecision(results=[decision("M1"), decision("M2", psk=True,
                                                        categories=["scam"], severity="low")]),  # alert without own ref
            BatchDecision(results=[decision("M1"), decision("M2", psk=False, refs=["M2"])]),  # no-alert with evidence
            BatchDecision(results=[decision("M1"), decision("M2", psk=True, categories=["gambling"],
                                                        severity="low", refs=["M1"])]),  # cross-post evidence
            BatchDecision(results=[decision("M1"), decision("M2", psk=True, categories=["gambling"],
                                                        severity="low", refs=["M2", "M2"])]),  # duplicate refs
            BatchDecision(results=[decision("M1"), decision("M2", psk=True, categories=["gambling"],
                                                        severity="none", refs=["M2"])]),  # alert without severity
            BatchDecision(results=[decision("M1"), decision("M2", psk=False, categories=["scam"])]),  # no-alert with categories
            BatchDecision(results=[decision("M1"), decision("M2", psk=True, categories=["gambling"],
                                                        severity="low", refs=["M2", "M2:L1"])]),  # citing pending evidence
        ]
        for batch in violations:
            engine = NewsletterV2Engine(StubProvider([batch]))
            with self.assertRaises(ProviderError, msg=str(batch)) as raised:
                await engine.analyze(two_post_request())
            self.assertTrue(str(raised.exception).startswith(CONTRACT_PREFIX))

    async def test_citing_pending_media_evidence_fails(self):
        request = NewsletterV2Request.model_validate({"request_id": "r1", "posts": [
            post("M1", "", media=[{
                "ref": "M1:MEDIA1", "kind": "video_description",
                "status": "pending", "text": "",
            }]),
        ]})
        provider = StubProvider([BatchDecision(results=[
            decision("M1", psk=True, categories=["gambling"], severity="low",
                     refs=["M1", "M1:MEDIA1"]),
        ])])
        engine = NewsletterV2Engine(provider)
        with self.assertRaises(ProviderError):
            await engine.analyze(request)

    async def test_available_media_evidence_can_be_cited(self):
        request = NewsletterV2Request.model_validate({"request_id": "r1", "posts": [
            post("M1", "video of the day", media=[{
                "ref": "M1:MEDIA1", "kind": "video_description",
                "status": "available",
                "text": "Synthetic video promotes betting to teenagers.",
            }]),
        ]})
        provider = StubProvider([BatchDecision(results=[
            decision("M1", psk=True, categories=["gambling"], severity="moderate",
                     refs=["M1", "M1:MEDIA1"]),
        ])])
        engine = NewsletterV2Engine(provider)
        response = await engine.analyze(request)
        self.assertTrue(response.results[0].parent_should_know)
        self.assertEqual(response.results[0].evidence_status, "sufficient")

    async def test_invalid_settings_rejected(self):
        with self.assertRaises(ValueError):
            NewsletterV2Engine(StubProvider([]), max_posts_per_call=0)


class ValidationUnitTests(unittest.TestCase):
    def test_validate_decisions_orders_by_request(self):
        request = two_post_request()
        results = validate_decisions(
            request, [decision("M2"), decision("M1")])
        self.assertEqual([r.post_id for r in results], ["M1", "M2"])

    def test_model_input_envelope(self):
        parsed = json.loads(model_input_json(two_post_request()))
        self.assertEqual(parsed["posts"][1]["links"][0]["inspection"]["inspection_status"],
                         "awaiting_retry")


if __name__ == "__main__":
    unittest.main()
