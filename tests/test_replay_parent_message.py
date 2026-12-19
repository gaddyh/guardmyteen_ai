import json
import unittest
from unittest.mock import AsyncMock

from guardmyteen_ai.contracts import Decision
from guardmyteen_ai.providers.openai import Completion, ProviderError
from experiments.replay_echo import PROMPT
from experiments.replay_parent_message import MESSAGE_INSTRUCTION, PROMPTS, ParentMessageDecision, evaluate, summarize


class ParentMessageTest(unittest.IsolatedAsyncioTestCase):
    def test_schema_only(self):
        schema = ParentMessageDecision.model_json_schema()
        self.assertEqual(schema["properties"].pop("parent_message")["anyOf"],
                         [{"type": "string"}, {"type": "null"}])
        schema["required"].remove("parent_message")
        self.assertEqual(schema, Decision.model_json_schema())

    async def test_decisions_drafts_and_errors_are_separate(self):
        snapshot = json.dumps({"messages": [{"id": "M1"}]})
        row = {"channel": "private", "reason": "U finding", "snapshot": snapshot,
               "evidence_valid": 1}
        provider = AsyncMock()
        provider.complete_structured.side_effect = [
            Completion(ParentMessageDecision(parent_should_know=True, reason="Concern",
                evidence_message_ids=["M1"], parent_message="Check in"), "m"),
            Completion(ParentMessageDecision(parent_should_know=False, reason="Benign",
                evidence_message_ids=[], parent_message=None), "m"),
            Completion(ParentMessageDecision(parent_should_know=True, reason="Concern",
                evidence_message_ids=["M1"], parent_message=None), "m"),
            ProviderError("test"),
        ]
        rows = await evaluate([(1, False, row), (2, True, row), (3, False, row), (4, True, row)],
                              provider, "m")
        for call in provider.complete_structured.await_args_list:
            self.assertEqual(call.kwargs["prompt"], PROMPT)
            self.assertEqual(call.kwargs["data"], snapshot)
            self.assertEqual(call.kwargs["schema_name"], "analysis_decision")
        s = summarize(rows)
        self.assertEqual(s["U+message"], dict(TP=2,FN=0,FP=0,TN=1,Errors=1))
        self.assertEqual(s["binary_flips"], 1)
        self.assertEqual(s["inconsistent_drafts"], 1)
        self.assertTrue(rows[0]["evidence_valid"])


    async def test_instructed_changes_only_prompt_suffix(self):
        snapshot = json.dumps({"messages": [{"id": "M1"}]})
        row = {"channel": "private", "reason": "U finding", "snapshot": snapshot,
               "evidence_valid": 1}
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            ParentMessageDecision(parent_should_know=True, reason="Concern",
                                  evidence_message_ids=["M1"], parent_message="Check in"), "m")
        for arm in PROMPTS:
            await evaluate([(1, False, row)], provider, "m", arm)
        original, instructed = [c.kwargs for c in provider.complete_structured.await_args_list]
        self.assertEqual(original.pop("prompt"), PROMPT)
        self.assertEqual(instructed.pop("prompt"), PROMPT + MESSAGE_INSTRUCTION + "\n")
        self.assertEqual(original, instructed)


if __name__ == "__main__":
    unittest.main()
