import json
from pathlib import Path
import unittest

from experiments.run import confusion_matrix, evaluate, expand_variants
from guardmyteen_ai.contracts import Decision
from guardmyteen_ai.providers.openai import Completion, ProviderError


class VariantTests(unittest.IsolatedAsyncioTestCase):
    def load_case(self):
        path = Path(__file__).resolve().parents[1] / "experiments" / "cases" / "sc01.json"
        return json.loads(path.read_text(encoding="utf-8"))

    async def test_expansion_and_matrix(self):
        case = self.load_case()
        variants = list(expand_variants(case))
        self.assertEqual([r["context"]["is_saved_contact"] for _, r in variants],
                         [False, True, None])
        self.assertEqual(case["request"]["context"]["is_saved_contact"], [False, True, None])
        for _, request in variants:
            self.assertEqual(request["previous_messages"], case["request"]["previous_messages"])
            self.assertEqual(request["latest_messages"], case["request"]["latest_messages"])

        class Fake:
            async def complete(self, *, prompt, data):
                state = json.loads(data)["context"]["is_saved_contact"]
                if state is None:
                    raise ProviderError("test error")
                return Completion(Decision(parent_should_know=not state,
                    category=None if state else "suspicious_contact",
                    reason="test", evidence_message_ids=[] if state else ["M2", "M3", "M4"]),
                    "fake")

        rows = await evaluate(case, "test prompt", Fake())
        self.assertEqual(confusion_matrix(True, rows),
                         {"TP": 1, "FN": 1, "FP": 0, "TN": 0, "errors": 1})
        self.assertTrue(rows[0]["evidence_exact"])
        self.assertFalse(rows[1]["decision"])
