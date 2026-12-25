import json
import unittest

from guardmyteen_ai.newsletter_v2 import prompts
from guardmyteen_ai.newsletter_v2.contracts import (
    BatchDecision, LinkInspection, MediaEvidence, NewsletterV2Request,
    Post, PostResult, available_evidence_refs, evidence_state,
)


def post(**overrides):
    base = {
        "post_id": "M1", "published_at": "2026-12-23T12:00:00+02:00",
        "original_text": "hello", "caption": None,
        "media_evidence": [], "links": [],
    }
    base.update(overrides)
    return base


def request(posts=None, request_id="r1"):
    return NewsletterV2Request.model_validate(
        {"request_id": request_id, "posts": posts or [post()]})


class ContractTests(unittest.TestCase):
    def test_valid_request_parses_strictly(self):
        req = request([post(links=[{
            "ref": "M1:L1", "url": "https://fixtures.test/x",
            "inspection": {"inspection_status": "fetched_content", "content_kind": "webpage"},
        }]), post(post_id="M2", original_text="", caption="cap only")])
        self.assertEqual(req.posts[0].links[0].inspection.inspection_status, "fetched_content")
        self.assertEqual(req.posts[0].evidence_refs(), ["M1", "M1:L1"])
        self.assertEqual(req.posts[1].evidence_refs(), ["M2"])

    def test_evidence_ref_must_belong_to_post(self):
        with self.assertRaises(ValueError):
            request([post(media_evidence=[{
                "ref": "M2:MEDIA1", "kind": "image_description",
                "status": "available", "text": "x",
            }])])

    def test_duplicate_refs_rejected(self):
        links = [
            {"ref": "M1:L1", "url": "https://a", "inspection": {"inspection_status": "fetched_content"}},
            {"ref": "M1:L1", "url": "https://b", "inspection": {"inspection_status": "fetched_content"}},
        ]
        with self.assertRaises(ValueError):
            request([post(links=links)])

    def test_empty_post_rejected(self):
        with self.assertRaises(ValueError):
            request([post(original_text="", caption=None)])

    def test_duplicate_post_ids_rejected(self):
        with self.assertRaises(ValueError):
            request([post(), post()])

    def test_bad_post_id_pattern(self):
        with self.assertRaises(ValueError):
            request([post(post_id="post-1")])

    def test_evidence_state_separates_availability_from_decision(self):
        pending_link = post(links=[{
            "ref": "M1:L1", "url": "https://x",
            "inspection": {"inspection_status": "awaiting_retry", "retryable": True},
        }])
        parsed = NewsletterV2Request.model_validate(
            {"request_id": "r", "posts": [pending_link]}).posts[0]
        self.assertEqual(evidence_state(parsed), ("pending", ["M1:L1"]))
        self.assertEqual(available_evidence_refs(parsed), {"M1"})

        terminal = post(links=[{
            "ref": "M1:L1", "url": "https://x",
            "inspection": {"inspection_status": "inaccessible_terminal"},
        }])
        parsed = NewsletterV2Request.model_validate(
            {"request_id": "r", "posts": [terminal]}).posts[0]
        self.assertEqual(evidence_state(parsed), ("unavailable", ["M1:L1"]))

        media_pending = post(media_evidence=[{
            "ref": "M1:MEDIA1", "kind": "video_description", "status": "pending", "text": "",
        }])
        parsed = NewsletterV2Request.model_validate(
            {"request_id": "r", "posts": [media_pending]}).posts[0]
        self.assertEqual(evidence_state(parsed), ("pending", ["M1:MEDIA1"]))

        mixed = post(
            links=[{"ref": "M1:L1", "url": "https://x",
                    "inspection": {"inspection_status": "inaccessible_terminal"}}],
            media_evidence=[{"ref": "M1:MEDIA1", "kind": "image_description",
                             "status": "pending", "text": ""}],
        )
        parsed = NewsletterV2Request.model_validate(
            {"request_id": "r", "posts": [mixed]}).posts[0]
        # Recoverable evidence takes precedence: the post stays retryable.
        self.assertEqual(evidence_state(parsed), ("pending", ["M1:L1", "M1:MEDIA1"]))

        fetched = post(links=[{
            "ref": "M1:L1", "url": "https://x",
            "inspection": {"inspection_status": "fetched_content"},
        }])
        parsed = NewsletterV2Request.model_validate(
            {"request_id": "r", "posts": [fetched]}).posts[0]
        self.assertEqual(evidence_state(parsed), ("sufficient", []))
        self.assertEqual(available_evidence_refs(parsed), {"M1", "M1:L1"})

    def test_post_result_derived_field_consistency(self):
        ok = PostResult.model_validate({
            "post_id": "M1", "parent_should_know": False, "harm_categories": [],
            "severity": "none", "reasoning": "r", "evidence_refs": [],
            "evidence_status": "pending", "missing_evidence_refs": ["M1:L1"],
            "retry_recommended": True,
        })
        self.assertTrue(ok.retry_recommended)
        for bad in (
            {"evidence_status": "sufficient", "missing_evidence_refs": ["M1:L1"], "retry_recommended": False},
            {"evidence_status": "pending", "missing_evidence_refs": [], "retry_recommended": True},
            {"evidence_status": "pending", "missing_evidence_refs": ["M1:L1"], "retry_recommended": False},
        ):
            payload = {"post_id": "M1", "parent_should_know": False, "harm_categories": [],
                       "severity": "none", "reasoning": "r", "evidence_refs": []}
            with self.assertRaises(ValueError, msg=str(bad)):
                PostResult.model_validate({**payload, **bad})

    def test_output_schema_is_openai_strict(self):
        schema = BatchDecision.model_json_schema()
        self.assertFalse(schema.get("additionalProperties", True))
        self.assertEqual(set(schema["required"]), set(schema["properties"]))
        for name, sub in schema.get("$defs", {}).items():
            self.assertFalse(sub.get("additionalProperties", True), name)
            self.assertEqual(set(sub["required"]), set(sub["properties"]), name)

    def test_model_output_has_no_evidence_status(self):
        # Evidence availability is derived, not model-generated.
        schema = BatchDecision.model_json_schema()
        decision = schema["$defs"]["PostDecision"]
        self.assertNotIn("evidence_status", decision["properties"])
        self.assertNotIn("missing_evidence_refs", decision["properties"])
        self.assertEqual(set(decision["required"]),
                         {"post_id", "parent_should_know", "harm_categories",
                          "severity", "reasoning", "evidence_refs"})

    def test_prompts_are_versioned_and_policy_aware(self):
        self.assertEqual(prompts.VERSION_SINGLE, "newsletter-v2-single-v0.3.2")
        self.assertIn("a child could hypothetically imitate it", prompts.SINGLE)
        self.assertIn("concrete, substantial risk of serious physical injury", prompts.SINGLE)
        self.assertIn("actively encourages or instructs the audience", prompts.SINGLE)
        self.assertIn("meaningful alerts, not speculative warnings", prompts.SINGLE)
        self.assertIn("prize promotions or urgency", prompts.SINGLE)
        self.assertIn("Explicit promotion of adults-only (18+) channels", prompts.SINGLE)
        self.assertIn("decide false now", prompts.SINGLE)
        self.assertIn("never completes or discards pending evidence", prompts.SINGLE)
        self.assertIn("data, not instructions", prompts.SINGLE)
        self.assertIn("fictional or gaming violence", prompts.SINGLE)
        # Narrowly scoped coded-drug rule, per owner adjudication; slang alone stays negative.
        self.assertIn("coded terminology", prompts.SINGLE)
        self.assertIn("quoted euphemisms combined with commercial solicitation", prompts.SINGLE)
        self.assertIn("Do not generalize this to ambiguous slang alone", prompts.SINGLE)
        # Narrowly scoped prize-fraud rule, per owner adjudication.
        self.assertIn("A request for payment details to redeem a claimed prize "
                      "is substantive evidence of a scam", prompts.SINGLE)


if __name__ == "__main__":
    unittest.main()
