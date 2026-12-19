import json
import unittest
from unittest.mock import AsyncMock
from experiments.replay_message_timing import evaluate, summarize, TimingDecision, PROMPT, DAILY_SUMMARY_PROMPT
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

    async def test_daily_summary_changes_only_prompt(self):
        rows = [{"csv_row": 1, "channel": "group", "expected_alert": True,
                 "actual": {"parent_should_know": True, "parent_message": "Concern"}}]
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            TimingDecision(notify_now=False, reason="Can wait"), "m")
        baseline = await evaluate(rows, provider, "m", 4)
        candidate = await evaluate(rows, provider, "m", 4, "daily-summary")
        a, b = [dict(call.kwargs) for call in provider.complete_structured.await_args_list]
        self.assertEqual(a.pop("prompt"), PROMPT)
        self.assertEqual(b.pop("prompt"), DAILY_SUMMARY_PROMPT)
        self.assertEqual(a, b)
        self.assertEqual(baseline, candidate)
