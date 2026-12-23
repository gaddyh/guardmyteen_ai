import asyncio
import json
import unittest

from guardmyteen_ai.newsletter_v2 import prompts
from guardmyteen_ai.newsletter_v2.contracts import (
    BatchDecision, BatchInterpretation, NewsletterV2Request, PostResult,
)
from guardmyteen_ai.newsletter_v2.runtime import (
    NewsletterV2Engine, model_input_json, stage_c_input_json,
    validate_interpretations, validate_results,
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


def result(post_id, *, status="decided", psk=False, categories=None, severity="none",
           refs=None, missing=None, reasoning="why"):
    return PostResult.model_validate({
        "post_id": post_id, "decision_status": status, "parent_should_know": psk,
        "harm_categories": categories or [], "severity": severity,
        "reasoning": reasoning, "evidence_refs": refs or [],
        "missing_evidence_refs": missing or [],
    })


class StubProvider:
    """Records prompts/data and returns scripted structured completions."""

    def __init__(self, decisions):
        self.decisions = decisions
        self.calls = []

    async def complete_structured(self, *, prompt, data, decision_type, schema_name):
        self.calls.append({"prompt": prompt, "data": data, "schema": schema_name})
        decision = self.decisions[min(len(self.calls) - 1, len(self.decisions) - 1)]
        return Completion(decision, "test-model", 11, 7)

    async def complete(self, *, prompt, data):
        raise NotImplementedError


def interpretation_payload(post_ids=("M1", "M2")):
    return BatchInterpretation.model_validate({"interpretations": [
        {
            "post_id": pid, "content_summary": f"summary {pid}", "harm_signals": [],
            "evaluability": "decidable", "cited_evidence_refs": [pid],
            "missing_evidence_refs": [],
        } for pid in post_ids
    ]})


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_architecture_b_happy_path(self):
        provider = StubProvider([BatchDecision(results=[
            result("M1"), result("M2", psk=True, categories=["gambling"],
                                 severity="low", refs=["M2", "M2:L1"]),
        ])])
        engine = NewsletterV2Engine(provider, architecture="b")
        response = await engine.analyze(two_post_request())
        self.assertEqual(response.model_calls, 1)
        self.assertEqual(response.analyzer_version, prompts.VERSION_SINGLE)
        self.assertEqual([r.post_id for r in response.results], ["M1", "M2"])
        self.assertEqual(provider.calls[0]["schema"], "newsletter_v2_batch")
        self.assertNotIn("request_id", json.loads(provider.calls[0]["data"]))
        self.assertEqual(response.input_tokens, 11)

    async def test_architecture_c_two_stage_pipeline(self):
        provider = StubProvider([
            interpretation_payload(),
            BatchDecision(results=[
                result("M1"),
                result("M2", status="awaiting_evidence", psk=None, missing=["M2:L1"]),
            ]),
        ])
        engine = NewsletterV2Engine(provider, architecture="c")
        response = await engine.analyze(two_post_request())
        self.assertEqual(response.model_calls, 2)
        self.assertIn(prompts.VERSION_STAGE_B, response.analyzer_version)
        prompts_used = [call["prompt"] for call in provider.calls]
        self.assertEqual(prompts_used, [prompts.STAGE_B, prompts.STAGE_C])
        stage_c_data = json.loads(provider.calls[1]["data"])
        self.assertEqual(stage_c_data["posts"][1]["available_evidence_refs"], ["M2", "M2:L1"])
        self.assertEqual(stage_c_data["posts"][1]["interpretation"]["post_id"], "M2")
        self.assertNotIn("original_text", json.dumps(stage_c_data))
        self.assertEqual(response.results[1].decision_status, "awaiting_evidence")

    async def test_architecture_b_chunking(self):
        class ChunkEchoProvider(StubProvider):
            async def complete_structured(self, *, prompt, data, decision_type, schema_name):
                self.calls.append({"prompt": prompt, "data": data, "schema": schema_name})
                batch = json.loads(data)
                decision = BatchDecision(results=[
                    result(p["post_id"]) for p in batch["posts"]])
                return Completion(decision, "test-model", 11, 7)

        posts = [post(f"M{i+1}", f"p{i+1}") for i in range(3)]
        request = NewsletterV2Request.model_validate({"request_id": "r1", "posts": posts})
        provider = ChunkEchoProvider([])
        engine = NewsletterV2Engine(provider, architecture="b", max_posts_per_call=2)
        response = await engine.analyze(request)
        self.assertEqual(response.model_calls, 2)
        self.assertEqual([p["post_id"] for p in json.loads(provider.calls[0]["data"])["posts"]],
                         ["M1", "M2"])
        self.assertEqual([r.post_id for r in response.results], ["M1", "M2", "M3"])

    async def test_contract_violations_are_operational_errors(self):
        violations = [
            BatchDecision(results=[result("M1")]),  # missing post
            BatchDecision(results=[result("M1"), result("M1")]),  # duplicate post
            BatchDecision(results=[result("M1"), result("M2", psk=True,
                                                        categories=["scam"], severity="low")]),  # positive without post ref
            BatchDecision(results=[result("M1"), result("M2", psk=False, refs=["M2"])]),  # negative with evidence
            BatchDecision(results=[result("M1"), result("M2", status="awaiting_evidence")]),  # deferral without missing refs
            BatchDecision(results=[result("M1"), result("M2", status="awaiting_evidence",
                                                       psk=True, missing=["M2:L1"])]),  # deferral with decision
            BatchDecision(results=[result("M1"), result("M2", psk=True, categories=["gambling"],
                                                        severity="low", refs=["M1"])]),  # cross-post evidence
            BatchDecision(results=[result("M1"), result("M2", psk=False, refs=["M2", "M2"])]),  # duplicate refs
            BatchDecision(results=[result("M1"), result("M2", psk=True, categories=["gambling"],
                                                        severity="none", refs=["M2"])]),  # positive without severity
            BatchDecision(results=[result("M1"), result("M2", psk=False, categories=["scam"])]),  # negative with categories
        ]
        for decision in violations:
            engine = NewsletterV2Engine(StubProvider([decision]), architecture="b")
            with self.assertRaises(ProviderError, msg=str(decision)):
                await engine.analyze(two_post_request())

    async def test_stage_b_violation_blocks_stage_c(self):
        bad = BatchInterpretation.model_validate({"interpretations": [
            {"post_id": "M1", "content_summary": "s", "harm_signals": [], "evaluability": "decidable",
             "cited_evidence_refs": ["M1"], "missing_evidence_refs": []},
        ]})
        provider = StubProvider([bad])
        engine = NewsletterV2Engine(provider, architecture="c")
        with self.assertRaises(ProviderError):
            await engine.analyze(two_post_request())
        self.assertEqual(len(provider.calls), 1)  # stage C never runs

    async def test_unknown_architecture_rejected(self):
        with self.assertRaises(ValueError):
            NewsletterV2Engine(StubProvider([]), architecture="a")


class ValidationUnitTests(unittest.TestCase):
    def test_validate_interpretations_missing_refs(self):
        request = two_post_request()
        payload = BatchInterpretation.model_validate({"interpretations": [
            {"post_id": "M1", "content_summary": "s", "harm_signals": [], "evaluability": "decidable",
             "cited_evidence_refs": ["M1"], "missing_evidence_refs": []},
            {"post_id": "M2", "content_summary": "s", "harm_signals": [], "evaluability": "unresolved",
             "cited_evidence_refs": ["M2"], "missing_evidence_refs": []},
        ]})
        with self.assertRaises(ProviderError):
            validate_interpretations(request, payload)

    def test_model_input_and_stage_c_helpers(self):
        request = two_post_request()
        parsed = json.loads(model_input_json(request))
        self.assertEqual(parsed["posts"][1]["links"][0]["inspection"]["inspection_status"], "awaiting_retry")
        stage_c = json.loads(stage_c_input_json(request, interpretation_payload()))
        self.assertEqual([p["post_id"] for p in stage_c["posts"]], ["M1", "M2"])


if __name__ == "__main__":
    unittest.main()
