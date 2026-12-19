import json
import unittest
from unittest.mock import AsyncMock
from experiments.replay_message_value import evaluate, summarize, MessageValue, PROMPT
from guardmyteen_ai.providers.openai import Completion, ProviderError


class DraftValueTest(unittest.IsolatedAsyncioTestCase):
    async def test_only_drafts_sent_and_error_not_suppression(self):
        rows = [
            {"csv_row": i, "channel": "private", "expected_alert": label,
             "u_reason": "DO NOT SEND", "actual": {"parent_should_know": flag, "parent_message": draft}}
            for i, (label, flag, draft) in enumerate([
                (False, True, "Benign"), (True, True, "Concern"), (False, False, None),
                (True, True, None), (True, True, "Other")])]
        provider = AsyncMock()
        provider.complete_structured.side_effect = [
            Completion(MessageValue(worth_interrupting=False, reason="Not worth it"), "m"),
            Completion(MessageValue(worth_interrupting=True, reason="Concern"), "m"),
            ProviderError("test")]
        result = await evaluate(rows, provider, "m")
        self.assertEqual(provider.complete_structured.await_count, 3)
        for call, draft in zip(provider.complete_structured.await_args_list, ("Benign", "Concern", "Other")):
            self.assertEqual(call.kwargs["prompt"], PROMPT)
            self.assertEqual(json.loads(call.kwargs["data"]), {"parent_message": draft})
        self.assertEqual(summarize(result)["U+message+value"], dict(TP=1,FN=0,FP=0,TN=2,Errors=2))
        self.assertEqual(summarize(result)["FP_removed"], 1)
