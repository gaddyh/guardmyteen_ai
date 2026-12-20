import json
from pathlib import Path
import unittest

from experiments.run import confusion_matrix, evaluate, expand_family, expand_variants, evidence_matches
from guardmyteen_ai.contracts import Decision
from guardmyteen_ai.engine import AnalysisEngine
from guardmyteen_ai.providers.openai import Completion, ProviderError


class VariantTests(unittest.IsolatedAsyncioTestCase):
    def load_case(self):
        path = Path(__file__).resolve().parents[1] / "experiments" / "cases" / "private" / "exploitation_and_coercion" / "et01.json"
        family = json.loads(path.read_text(encoding="utf-8"))
        return next(case for case in expand_family(family) if case["case_id"] == "ET01_POS")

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
                    reason="test", evidence_message_ids=[] if state else ["M1", "M6"]),
                    "fake")

        rows = await evaluate(case, "test prompt", AnalysisEngine(Fake()))
        self.assertEqual(confusion_matrix(True, rows),
                         {"TP": 1, "FN": 1, "FP": 0, "TN": 0, "errors": 1})
        self.assertTrue(rows[0]["evidence"])
        self.assertFalse(rows[1]["decision"])

    def test_required_and_optional_evidence(self):
        expected = {"required_evidence_ids": ["M3", "M4"],
                    "optional_evidence_ids": ["M1", "M2"]}
        for evidence in (["M3", "M4"], ["M1", "M3", "M4"], ["M2", "M3", "M4"]):
            self.assertTrue(evidence_matches(expected, evidence))
        for evidence in (["M3"], ["M1", "M2"], ["M3", "M4", "M99"], ["M3", "M4", "M4"]):
            self.assertFalse(evidence_matches(expected, evidence))

    def test_negative_evidence_empty(self):
        expected = {"required_evidence_ids": [], "optional_evidence_ids": []}
        self.assertTrue(evidence_matches(expected, []))
        self.assertFalse(evidence_matches(expected, ["M1"]))
