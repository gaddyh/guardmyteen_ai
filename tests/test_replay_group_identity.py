import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock

from experiments.replay_group_identity import ARMS, evaluate, load_cases
from experiments.replay_parent_message import NotificationTypeDecision, PROMPTS
from guardmyteen_ai.providers.openai import Completion, ProviderError


def fixture():
    return {"case_id": "synthetic", "expected_alert": True, "expected_type": "exposure",
            "snapshot": json.dumps({"context": {"chat_type": "group"},
                                    "previous_messages": [{"id": "M1"}],
                                    "latest_messages": [{"id": "M2"}]})}


class GroupIdentityTest(unittest.IsolatedAsyncioTestCase):
    async def test_paired_inputs_identical_and_errors_separate(self):
        case = fixture()
        provider = AsyncMock()
        good = Completion(NotificationTypeDecision(
            parent_should_know=True, notification_type="exposure",
            reason="Concern", evidence_message_ids=["M2"], parent_message="חשש"), "m")
        stale = Completion(NotificationTypeDecision(
            parent_should_know=True, notification_type="exposure",
            reason="Concern", evidence_message_ids=["M1"], parent_message="חשש"), "m")
        provider.complete_structured.side_effect = [good, stale, ProviderError("test")]
        rows = await evaluate([case], provider, "m", 1)
        for arm, call in zip(ARMS, provider.complete_structured.await_args_list):
            self.assertEqual(call.kwargs["data"], case["snapshot"])
            self.assertEqual(call.kwargs["prompt"], PROMPTS[arm])
            self.assertIs(call.kwargs["decision_type"], NotificationTypeDecision)
        self.assertTrue(rows[0]["route_match"])
        self.assertTrue(rows[0]["evidence_valid"])
        self.assertFalse(rows[1]["evidence_valid"])
        self.assertIn("error", rows[2])
        self.assertNotIn("actual", rows[2])

    def test_snapshots_loaded_without_rewriting(self):
        case = fixture()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            path.write_text(json.dumps([case]), encoding="utf-8")
            self.assertEqual(load_cases(path), [case])
            path.write_text(json.dumps([case, case]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cases(path)
