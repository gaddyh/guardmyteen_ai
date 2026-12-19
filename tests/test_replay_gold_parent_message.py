import json
import unittest
from unittest.mock import AsyncMock
from experiments.optimization.dataset import Item, fingerprint
from experiments.replay_echo import PROMPT_SHA
from experiments.replay_gold_parent_message import evaluate, match_baseline, summarize
from experiments.replay_parent_message import ParentMessageDecision, PROMPTS
from guardmyteen_ai.providers.openai import Completion


class GoldParentMessageTest(unittest.IsolatedAsyncioTestCase):
    async def test_baseline_and_candidate(self):
        item = Item("TEST", "base", "TEST", json.dumps({"previous_messages": [],
                    "latest_messages": [{"id": "M1"}]}),
                    {"parent_should_know": True, "required_evidence_ids": ["M1"], "optional_evidence_ids": []})
        items = {"private": [item]}
        old = {"channel": "private", "case": item.key, "expected_alert": True,
               "u_decision": True, "u": {"reason": "Concern"}}
        report = {"model": "m", "manifest": {"dataset": "gold", "repeats": 1,
                  "u_prompt_sha": PROMPT_SHA, "channels": {"private": {"sha256": fingerprint([item])}}},
                  "rows": [old]}
        baseline = match_baseline(report, items, "m")
        with self.assertRaises(ValueError):
            match_baseline(report, items, "other")
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            ParentMessageDecision(parent_should_know=True, reason="Concern",
                                  evidence_message_ids=["M1"], parent_message="Draft"), "m")
        rows = await evaluate(items, baseline, provider, "m")
        self.assertEqual(provider.complete_structured.call_args.kwargs["prompt"], PROMPTS["instructed"])
        self.assertEqual(provider.complete_structured.call_args.kwargs["data"], item.conversation)
        provider.complete.assert_not_called()
        self.assertEqual(summarize(rows)["U+message"]["TP"], 1)
        self.assertEqual(rows[0]["actual"]["parent_message"], "Draft")
        report["manifest"]["channels"]["private"]["sha256"] = "changed"
        with self.assertRaises(ValueError):
            match_baseline(report, items, "m")

    async def test_candidate_only_traffic_does_not_invent_baseline(self):
        from experiments.replay_parent_message import NotificationTypeDecision
        item = Item("NEG", "base", "NEG", json.dumps({"previous_messages": [],
                    "latest_messages": [{"id": "M1"}]}),
                    {"parent_should_know": False, "required_evidence_ids": [], "optional_evidence_ids": []})
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            NotificationTypeDecision(parent_should_know=True, reason="Concern",
                evidence_message_ids=["M1"], parent_message="Draft", notification_type="exposure"), "m")
        rows = await evaluate({"group": [item]}, None, provider, "m", "notification-type")
        self.assertEqual(provider.complete_structured.await_count, 1)
        self.assertNotIn("u_decision", rows[0])
        result = summarize(rows)
        self.assertNotIn("U", result)
        self.assertEqual(result["U+message"]["FP"], 1)
        self.assertEqual(result["notification_by_expected_alert"]["False"]["exposure"], 1)
