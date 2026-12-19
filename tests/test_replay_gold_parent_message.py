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
