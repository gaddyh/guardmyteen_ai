import json
import unittest
from unittest.mock import AsyncMock
from experiments.replay_message_timing import evaluate, summarize, TimingDecision, PROMPT
from guardmyteen_ai.providers.openai import Completion, ProviderError


class DraftTimingTest(unittest.IsolatedAsyncioTestCase):
    async def test_timing_does_not_change_detection(self):
        rows = [
            {"csv_row": i, "channel": "private", "expected_alert": label,
             "u_reason": "DO NOT SEND", "actual": {"parent_should_know": flag, "parent_message": draft}}
            for i, (label, flag, draft) in enumerate([
                (False, True, "Benign"), (True, True, "Concern"), (False, False, None),
                (True, True, None), (True, True, "Other")])]
        provider = AsyncMock()
        provider.complete_structured.side_effect = [
            Completion(TimingDecision(notify_now=False, reason="Can wait"), "m"),
            Completion(TimingDecision(notify_now=True, reason="Concern"), "m"),
            ProviderError("test")]
        result = await evaluate(rows, provider, "m", 4)
        self.assertEqual(provider.complete_structured.await_count, 3)
        for call, draft in zip(provider.complete_structured.await_args_list, ("Benign", "Concern", "Other")):
            self.assertEqual(call.kwargs["prompt"], PROMPT)
            self.assertEqual(json.loads(call.kwargs["data"]),
                             {"parent_message": draft, "next_scheduled_update_in_hours": 4})
        self.assertEqual([r["timing"] for r in result],
                         ["later", "immediate", "no_update", "unresolved", "unresolved"])
        s = summarize(result)
        self.assertEqual(s["U"], dict(TP=3,FN=0,FP=1,TN=1,Errors=0))
        self.assertEqual(s["timing_errors"], 2)
        self.assertEqual(s["timing_by_expected_alert"]["True"]["unresolved"], 2)
