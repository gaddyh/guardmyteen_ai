import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from experiments.replay_gold_filter import evaluate, summarize
from experiments.replay_alert_filter import ARMS, AlertDecision, SuppressionDecision
from experiments.replay_echo import PROMPT
from guardmyteen_ai.contracts import Decision
from guardmyteen_ai.providers.openai import Completion, ProviderError


class GoldFilterTest(unittest.IsolatedAsyncioTestCase):
    async def test_selective_routing_and_errors(self):
        conversation = json.dumps({"previous_messages": [], "latest_messages": [{"id": "M1"}]})
        items = [SimpleNamespace(key=str(i), family="family", conversation=conversation,
                                 expected={"parent_should_know": e, "required_evidence_ids": [],
                                           "optional_evidence_ids": ["M1"]})
                 for i, e in enumerate((False, True, False, True, True, True))]
        def u(flag):
            return Completion(Decision(parent_should_know=flag, reason="U", evidence_message_ids=["M1"]), "m")
        def d(flag):
            return Completion(AlertDecision(should_alert=flag, reason="D"), "m")
        provider = AsyncMock()
        provider.complete.side_effect = [u(True), u(True), u(False), u(False), ProviderError("U"), u(True)]
        provider.complete_structured.side_effect = [d(False), d(False), ProviderError("D")]
        rows = await evaluate({"private": items}, provider, "m")
        self.assertEqual(provider.complete.await_count, 6)
        self.assertEqual(provider.complete_structured.await_count, 3)
        for call in provider.complete.await_args_list:
            self.assertEqual(call.kwargs, {"prompt": PROMPT, "data": conversation})
        for call in provider.complete_structured.await_args_list:
            self.assertEqual(call.kwargs["prompt"], ARMS["D"])
            self.assertEqual(json.loads(call.kwargs["data"]), {"conversation": json.loads(conversation)})
        s = summarize(rows)
        self.assertEqual(s["U"], dict(TP=2,FN=1,FP=1,TN=1,Errors=1))
        self.assertEqual(s["U+D"], dict(TP=0,FN=2,FP=0,TN=2,Errors=2))
        self.assertEqual(s["FP_removed"], 1)
        self.assertEqual(s["TP_lost"], 1)
        self.assertEqual(s["D_errors"], 1)


    async def test_E_selective_cascade(self):
        conversation = json.dumps({"previous_messages": [], "latest_messages": [{"id": "M1"}]})
        items = [SimpleNamespace(key=str(i), family="family", conversation=conversation,
                                 expected={"parent_should_know": e, "required_evidence_ids": [],
                                           "optional_evidence_ids": ["M1"]})
                 for i, e in enumerate((False, True, False))]
        provider = AsyncMock()
        provider.complete.side_effect = [
            Completion(Decision(parent_should_know=flag, reason="U", evidence_message_ids=["M1"]), "m")
            for flag in (True, True, False)]
        provider.complete_structured.side_effect = [
            Completion(SuppressionDecision(should_suppress=True, reason="Benign"), "m"),
            Completion(SuppressionDecision(should_suppress=False, reason="Keep"), "m")]
        rows = await evaluate({"private": items}, provider, "m", arm="E")
        self.assertEqual(provider.complete_structured.await_count, 2)
        self.assertEqual(provider.complete_structured.call_args.kwargs["prompt"], ARMS["E"])
        self.assertEqual(summarize(rows, "E")["U+E"], dict(TP=1,FN=0,FP=0,TN=2,Errors=0))
        self.assertEqual(summarize(rows, "E")["FP_removed"], 1)


if __name__ == "__main__":
    unittest.main()
