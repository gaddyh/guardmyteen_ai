import importlib.util
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

from experiments.optimization.dataset import family_id, load_items, split_families, check_heldout
from experiments.optimization.metric import score_decision, compare_results
from experiments.optimization.run_gepa import decode_input, optimize, main as gepa_main
from experiments.optimization.run_ab import AMBIGUITY, prompts, main as ab_main
from experiments.optimization.comparison import repeated_comparison, family_scores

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

    def test_ambiguity_only_appends_instruction(self):
        from guardmyteen_ai.engine import ANALYZERS
        a, b = prompts("ambiguity")
        self.assertEqual(a, ANALYZERS["private"].PROMPT)
        self.assertEqual(b, a + AMBIGUITY + "\n")

    def test_ambiguity_cli_artifacts(self):
        def fake(items, prompt, model, key, *, include_details):
            self.assertTrue(include_details)
            return {i.key: {"label": "TP" if i.expected["parent_should_know"] else "TN",
                            "evidence_ok": True, "reason": "Ambiguous word",
                            "evidence_message_ids": []} for i in items}
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"OPENAI_API_KEY":"fake", "OPENAI_MODEL":"fake"}), \
             patch("experiments.optimization.run_ab.assess", side_effect=fake):
            output = Path(tmp) / "out"
            self.assertEqual(ab_main(["--experiment", "ambiguity", "--output", str(output), "--repeats", "1"]), 0)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["student_calls"], 112)
            self.assertEqual(report["added_instruction"], AMBIGUITY)
            self.assertEqual(report["gold"]["cases"][0]["candidate"]["reason"], "Ambiguous word")
            self.assertEqual((output / "candidate.txt").read_text(), (output / "baseline.txt").read_text() + AMBIGUITY + "\n")

    def test_ab_only_changes_first_sentence(self):
        a, b = prompts()
        self.assertNotEqual(a.splitlines()[0], b.splitlines()[0])
        self.assertEqual(a.splitlines()[1:], b.splitlines()[1:])

    def test_repeated_comparison_and_family_macro(self):
        items = load_items([CASES], "private")
        calls = []
        def fake(items, prompt, model, key):
            calls.append(prompt)
            return {i.key: {"label": "TP" if i.expected["parent_should_know"] else
                            ("FP" if prompt == "a" and i.family == "HC01" else "TN"),
                            "evidence_ok": True} for i in items}
        report = repeated_comparison(items, "a", "b", "fake", "fake", 3, assess=fake)
        self.assertEqual(calls, ["a", "b", "b", "a", "a", "b"])
        self.assertEqual(report["candidate"]["FP"], 0)
        self.assertEqual(report["family_macro_accuracy"]["candidate"], 1.0)
        self.assertNotEqual(report["accuracy"]["baseline"], report["family_macro_accuracy"]["baseline"])
        self.assertEqual(len(report["rounds"]), 3)
        self.assertTrue(report["fp_improved"])
        scores = [float(i.family != "HC01") for i in items]
        by, macro = family_scores(items, scores)
        self.assertEqual(by["HC01"], 0)
        self.assertAlmostEqual(macro, 1 - 1 / len(by))

    def test_ab_cli_artifacts(self):
        def fake(items, prompt, model, key):
            return {i.key: {"label": "TP" if i.expected["parent_should_know"] else "TN",
                            "evidence_ok": True} for i in items}
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"OPENAI_API_KEY":"fake", "OPENAI_MODEL":"fake"}), \
             patch("experiments.optimization.run_ab.assess", side_effect=fake):
            output = Path(tmp) / "out"
            self.assertEqual(ab_main(["--output", str(output), "--repeats", "1"]), 0)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["student_calls"], 112)
            self.assertEqual(report["gold"]["accuracy"]["candidate"], 1.0)
            self.assertNotEqual((output / "baseline.txt").read_text(), (output / "candidate.txt").read_text())

    def test_no_change_skips_all_comparison_calls(self):
        a, _ = prompts()
        def fake_optimize(*args, diagnostics, **kwargs):
            diagnostics.update(selected_index=0)
            return a
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"OPENAI_API_KEY":"fake", "OPENAI_MODEL":"fake"}), \
             patch("experiments.optimization.run_gepa.optimize", side_effect=fake_optimize), \
             patch("experiments.optimization.run_gepa.assess") as assess:
            output = Path(tmp) / "out"
            self.assertEqual(gepa_main(["--output", str(output)]), 0)
            assess.assert_not_called()
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["status"], "no_change")
            self.assertIsNone(report["gold"])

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

        diagnostics = {}
        result = optimize(train, val, "baseline\n", "fake", "fake", "fake", 30, 2, 42,
                          call=fake, reflection_lm=Reflection("openai/fake", cache=False),
                          diagnostics=diagnostics, selection="family")
        self.assertIn("baseline\n", seen)
        self.assertEqual(result, "better")
        self.assertGreaterEqual(diagnostics["evaluated_candidates_including_seed"], 2)
        self.assertEqual(diagnostics["candidates"][diagnostics["selected_index"]]["family_macro_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
