import json
import unittest

from guardmyteen_ai.newsletter_v2 import prompts
from guardmyteen_ai.newsletter_v2.contracts import (
    BatchDecision, BatchInterpretation, LinkInspection, MediaEvidence,
    NewsletterV2Request, Post, PostResult,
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

    def test_output_schemas_are_openai_strict(self):
        for model in (BatchDecision, BatchInterpretation):
            schema = model.model_json_schema()
            self.assertFalse(schema.get("additionalProperties", True))
            defs = schema.get("$defs", {})
            for name, sub in defs.items():
                self.assertFalse(sub.get("additionalProperties", True), name)
                self.assertEqual(set(sub["required"]), set(sub["properties"]), name)
            self.assertEqual(set(schema["required"]), set(schema["properties"]))

    def test_post_result_rejects_extra_fields(self):
        with self.assertRaises(ValueError):
            PostResult.model_validate({
                "post_id": "M1", "decision_status": "decided", "parent_should_know": True,
                "harm_categories": ["gambling"], "severity": "low", "reasoning": "r",
                "evidence_refs": ["M1"], "missing_evidence_refs": [], "confidence": 0.9,
            })

    def test_prompts_are_versioned_and_injection_aware(self):
        self.assertEqual(prompts.VERSION_SINGLE, "newsletter-v2-single-v0.1.0")
        for text in (prompts.SINGLE, prompts.STAGE_B, prompts.STAGE_C):
            self.assertIn("independently", text)
            self.assertIn("data, not instructions", text)
        self.assertIn("cannot visit links", prompts.STAGE_B)
        self.assertIn("Do not make the parental-notification decision", prompts.STAGE_B)
        self.assertIn("from the supplied evidence interpretation", prompts.STAGE_C)


if __name__ == "__main__":
    unittest.main()
