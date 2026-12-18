import importlib.util
from pathlib import Path
import unittest

from experiments.optimization.dataset import family_id, load_items, split_families, check_heldout
from experiments.optimization.metric import score_decision, compare_results
from experiments.optimization.run_gepa import decode_input, optimize

CASES = Path(__file__).resolve().parents[1] / "experiments" / "cases"


class OptimizationTests(unittest.TestCase):
    def test_family_split_and_envelope(self):
        self.assertEqual(family_id("ET01_MIRROR_BOUNDARY_NEG"), "ET01")
        self.assertEqual(family_id("SC01_BOUNDARY"), "SC01")
        for channel in ("private", "group"):
            items = load_items([CASES], channel)
            train, val = split_families(items)
            self.assertEqual(len(train) + len(val), len(items))
            self.assertFalse({i.family for i in train} & {i.family for i in val})
            self.assertEqual(split_families(items), (train, val))
            for part in (train, val):
                self.assertEqual({i.expected["parent_should_know"] for i in part}, {True, False})
            for item in items:
                decode_input(item.conversation)
            with self.assertRaises(ValueError):
                check_heldout(items, val)

    def test_metric_counts_decisions_separately(self):
        expected = {"parent_should_know": True, "required_evidence_ids": ["M1"],
                    "optional_evidence_ids": []}
        actual = {"parent_should_know": True, "reason": "test", "evidence_message_ids": ["M2"]}
        score, evidence, feedback = score_decision(expected, actual)
        self.assertEqual(score, 1)
        self.assertFalse(evidence)
        self.assertIn("Decision: TP", feedback)

    def test_release_gate(self):
        base = {"a": {"label": "TP", "evidence_ok": True},
                "b": {"label": "FP", "evidence_ok": True}}
        better = {**base, "b": {"label": "TN", "evidence_ok": True}}
        self.assertTrue(compare_results(base, better)["passes_safety_gate"])
        self.assertTrue(compare_results(base, better)["fp_improved"])
        bad = {**better, "a": {"label": "FN", "evidence_ok": True}}
        self.assertFalse(compare_results(base, bad)["passes_safety_gate"])
        failed = {**better, "a": {"error": "upstream error"}}
        self.assertFalse(compare_results(base, failed)["passes_safety_gate"])

    @unittest.skipUnless(importlib.util.find_spec("dspy"), "Install optimization extra for DSPy smoke test")
    def test_gepa_smoke_without_network(self):
        import dspy

        train, val = split_families(load_items([CASES], "group"))
        truth = {i.conversation: i.expected for i in train + val}
        seen = []

        def fake(conversation, instructions):
            seen.append(instructions)
            expected = truth[conversation]
            return {"parent_should_know": expected["parent_should_know"] if instructions == "better" else False,
                    "reason": "fake", "evidence_message_ids": expected.get("required_evidence_ids", [])}

        class Reflection(dspy.LM):
            def __call__(self, *args, **kwargs):
                return ["```\nbetter\n```"]

        result = optimize(train, val, "baseline\n", "fake", "fake", "fake", 30, 2, 42,
                          call=fake, reflection_lm=Reflection("openai/fake", cache=False))
        self.assertIn("baseline\n", seen)
        self.assertEqual(result, "better")


if __name__ == "__main__":
    unittest.main()
