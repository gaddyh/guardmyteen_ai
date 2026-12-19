import json
import unittest
from unittest.mock import AsyncMock

from experiments.replay_alert_filter import ARMS, AlertDecision, FILTER_PROMPT, ORDINARY_LIFE_PROMPT, PARENT_VALUE_PROMPT, PRIVACY_BALANCE_PROMPT, SuppressionDecision, counts, evaluate, filter_input
from guardmyteen_ai.providers.openai import Completion, ProviderError


class AlertFilterTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.row = {"snapshot": '{"messages":[{"id":"M1","text":"hello"}]}',
                    "reason": "Cached finding", "evidence": '["M1"]',
                    "evidence_valid": 1, "channel": "group"}

    def test_input_is_only_conversation_and_cached_finding(self):
        data = json.loads(filter_input(self.row))
        self.assertEqual(set(data), {"conversation", "finding"})
        self.assertEqual(data["conversation"], json.loads(self.row["snapshot"]))
        self.assertEqual(data["finding"], {"parent_should_know": True, "reason": "Cached finding",
                                            "evidence_message_ids": ["M1"]})

    async def test_cached_u_and_filter_errors(self):
        provider = AsyncMock()
        provider.complete_structured.side_effect = [
            Completion(AlertDecision(should_alert=False, reason="Benign"), "student"),
            Completion(AlertDecision(should_alert=True, reason="Concern"), "student"),
            ProviderError("test"),
        ]
        results = await evaluate([(1, True, self.row), (2, False, self.row),
                                  (3, False, self.row)], provider, "student")
        self.assertEqual(provider.complete_structured.await_count, 3)
        provider.complete.assert_not_called()
        for call in provider.complete_structured.await_args_list:
            self.assertEqual(call.kwargs["prompt"], FILTER_PROMPT)
            self.assertEqual(call.kwargs["data"], filter_input(self.row))
        self.assertEqual(counts(results, filtered=False),
                         dict(TP=2, FN=0, FP=1, TN=0, Errors=0))
        self.assertEqual(counts(results, filtered=True),
                         dict(TP=1, FN=0, FP=0, TN=1, Errors=1))

    async def test_unanchored_arms_share_input_and_schema(self):
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            AlertDecision(should_alert=True, reason="Concern"), "student")
        for arm in ("A", "B", "C", "D"):
            await evaluate([(1, True, self.row)], provider, "student", arm)
        a, b, c, d = [call.kwargs for call in provider.complete_structured.await_args_list]
        self.assertEqual(a["prompt"], FILTER_PROMPT)
        self.assertEqual(b["prompt"], ORDINARY_LIFE_PROMPT)
        self.assertEqual(ARMS["A"].splitlines()[1:], ARMS["B"].splitlines()[1:])
        self.assertEqual(c["prompt"], PARENT_VALUE_PROMPT)
        self.assertEqual(d["prompt"], PRIVACY_BALANCE_PROMPT)
        self.assertEqual(ARMS["A"].splitlines()[1:], ARMS["D"].splitlines()[1:])
        self.assertEqual(a["data"], d["data"])
        self.assertEqual(a["decision_type"], d["decision_type"])
        self.assertEqual(a["schema_name"], d["schema_name"])
        self.assertEqual(ARMS["A"].splitlines()[1:], ARMS["C"].splitlines()[1:])
        self.assertEqual(a["data"], b["data"])
        self.assertEqual(a["data"], c["data"])
        self.assertEqual(json.loads(a["data"]), {"conversation": json.loads(self.row["snapshot"])})
        self.assertEqual(a["decision_type"], b["decision_type"])
        self.assertEqual(a["schema_name"], b["schema_name"])
        self.assertEqual(a["decision_type"], c["decision_type"])
        self.assertEqual(a["schema_name"], c["schema_name"])
        provider.complete.assert_not_called()

    async def test_F_teen_privacy_uses_same_input_and_schema_as_D(self):
        provider = AsyncMock()
        provider.complete_structured.return_value = Completion(
            AlertDecision(should_alert=False, reason="Ordinary private life"), "student")
        for arm in ("D", "F"):
            await evaluate([(1, True, self.row)], provider, "student", arm)
        d, f = [call.kwargs for call in provider.complete_structured.await_args_list]
        self.assertEqual(f["prompt"], ARMS["F"])
        self.assertNotEqual(d["prompt"], f["prompt"])
        for key in ("data", "decision_type", "schema_name"):
            self.assertEqual(d[key], f[key])
        provider.complete.assert_not_called()

    async def test_E_inverts_suppression_not_errors(self):
        provider = AsyncMock()
        provider.complete_structured.side_effect = [
            Completion(SuppressionDecision(should_suppress=True, reason="Benign"), "student"),
            Completion(SuppressionDecision(should_suppress=False, reason="Keep"), "student"),
            ProviderError("test"),
        ]
        results = await evaluate([(1, True, self.row), (2, False, self.row),
                                  (3, False, self.row)], provider, "student", "E")
        for call in provider.complete_structured.await_args_list:
            self.assertEqual(call.kwargs["prompt"], ARMS["E"])
            self.assertEqual(call.kwargs["decision_type"], SuppressionDecision)
            self.assertEqual(call.kwargs["data"], filter_input(self.row, "A"))
        self.assertEqual(results[0]["actual"]["should_suppress"], True)
        self.assertEqual(results[1]["actual"]["should_alert"], True)
        self.assertEqual(counts(results, filtered=True), dict(TP=1, FN=0, FP=0, TN=1, Errors=1))

    def test_all_confusion_cells(self):
        results = [{"expected_alert": e, "u_decision": True,
                    "actual": {"should_alert": a}}
                   for e in (True, False) for a in (True, False)]
        self.assertEqual(counts(results, filtered=True),
                         dict(TP=1, FN=1, FP=1, TN=1, Errors=0))


if __name__ == "__main__":
    unittest.main()

