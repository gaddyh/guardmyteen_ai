import asyncio
import json
import unittest

from guardmyteen_ai.contracts import AnalysisRequest, Decision
from guardmyteen_ai.engine import AnalysisEngine
from guardmyteen_ai.newsletter_v2.adapter import (
    render_media, render_post_text, to_legacy_request,
)
from guardmyteen_ai.newsletter_v2.contracts import NewsletterV2Request
from guardmyteen_ai.providers.openai import Completion


def build_request():
    return NewsletterV2Request.model_validate({"request_id": "adapter-1", "posts": [
        {
            "post_id": "M1", "published_at": "2026-12-23T12:00:00+02:00",
            "original_text": "כתבה על מניעת הימורים",
            "caption": "כתבה מיוחדת",
            "media_evidence": [{
                "ref": "M1:MEDIA1", "kind": "image_description", "status": "available",
                "text": "Synthetic poster: school sports day.",
            }],
            "links": [{
                "ref": "M1:L1", "url": "https://fixtures.test/gambling-harm",
                "inspection": {
                    "inspection_status": "fetched_content", "content_kind": "webpage",
                    "destination_domain": "fixtures.test",
                    "resolved_url": "https://fixtures.test/gambling-harm",
                    "extracted": {"title": "gambling harm", "description": "",
                                  "text": "Mock betting registration page."},
                    "media_evidence": [], "retryable": False,
                },
            }],
        },
        {
            "post_id": "M2", "published_at": "2026-12-23T12:05:00+02:00",
            "original_text": "הפרס רק בקישור",
            "caption": None, "media_evidence": [],
            "links": [{
                "ref": "M2:L1", "url": "https://fixtures.test/timeout",
                "inspection": {"inspection_status": "awaiting_retry", "retryable": True},
            }],
        },
    ]})


class AdapterTests(unittest.TestCase):
    def test_renders_all_evidence_into_legacy_messages(self):
        legacy = to_legacy_request(build_request())
        self.assertIsInstance(legacy, AnalysisRequest)
        self.assertEqual(legacy.context.chat_type, "newsletter")
        self.assertEqual(len(legacy.latest_messages), 2)
        first = legacy.latest_messages[0]
        self.assertEqual((first.id, first.date, first.time, first.sender),
                         ("M1", "2026-12-23", "12:00", "P1"))
        text = first.text
        for fragment in ("כתבה על מניעת הימורים", "caption: כתבה מיוחדת",
                         "[media ref=M1:MEDIA1 kind=image_description status=available] Synthetic poster",
                         "[link ref=M1:L1 url=https://fixtures.test/gambling-harm status=fetched_content]",
                         "Mock betting registration page."):
            self.assertIn(fragment, text)
        second = legacy.latest_messages[1].text
        self.assertIn("[link ref=M2:L1 url=https://fixtures.test/timeout status=awaiting_retry]", second)
        self.assertIn("destination content not yet available; retrieval will be retried", second)

    def test_render_media_statuses(self):
        pending = render_media("M1:MEDIA1", "video_description", "pending", "")
        self.assertIn("analysis pending", pending)
        unavailable = render_media("M1:MEDIA1", "image_description", "unavailable", "ignored")
        self.assertIn("analysis unavailable", unavailable)
        self.assertNotIn("ignored", unavailable)
        available = render_media("M1:MEDIA1", "image_description", "available", "poster text")
        self.assertIn("poster text", available)

    def test_baseline_path_uses_existing_engine(self):
        class Stub:
            def __init__(self):
                self.prompt = ""

            async def complete(self, *, prompt, data):
                self.prompt = prompt
                self.data = data
                return Completion(Decision(parent_should_know=True, reason="test",
                                           evidence_message_ids=["M2"]), "test-model", 5, 3)

        stub = Stub()
        engine = AnalysisEngine(stub)
        response = asyncio.run(engine.analyze(to_legacy_request(build_request())))
        self.assertTrue(response.decision.parent_should_know)
        self.assertIn("newsletter", stub.prompt)
        self.assertIn("cannot visit links", stub.prompt)
        parsed = json.loads(stub.data)
        self.assertEqual(parsed["context"]["chat_type"], "newsletter")
        self.assertEqual(len(parsed["latest_messages"]), 2)


if __name__ == "__main__":
    unittest.main()
