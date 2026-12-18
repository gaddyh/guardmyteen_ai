"""Offline tests for multi-case experiment discovery and scoring."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

spec = importlib.util.spec_from_file_location(
    "playground_runner", Path(__file__).resolve().parents[1] / "experiments" / "run.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class PlaygroundRunnerTests(unittest.TestCase):
    def test_recursive_discovery_deduplicates_paths(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            category = root / "private" / "suspicious_contact"
            category.mkdir(parents=True)
            first = category / "pos.json"
            second = category / "neg.json"
            first.write_text("{}")
            second.write_text("{}")
            (category / "notes.txt").write_text("not a case")
            self.assertEqual(
                runner.discover_cases([root, category, first]),
                [second, first],
            )

    def test_saved_contact_variants_derive_chat_name(self):
        context = {"chat_type": "private", "chat_name": "Daniel",
                   "is_saved_contact": [False, True, None]}
        case = {"request": {"context": context, "latest_messages": []}}
        variants = list(runner.expand_variants(case))
        self.assertEqual(
            [(v["context"]["is_saved_contact"], v["context"]["chat_name"])
             for _, v in variants],
            [(False, None), (True, "Daniel"), (None, None)],
        )
        self.assertIn('chat_name="Daniel"', variants[1][0])
        self.assertEqual(context["chat_name"], "Daniel")
        context["chat_name"] = None
        with self.assertRaisesRegex(ValueError, "nonblank chat_name"):
            list(runner.expand_variants(case))

    def test_mixed_ground_truth_and_operational_errors(self):
        def case(expected):
            return {"expected": {"parent_should_know": expected}}

        def row(actual, match):
            return {"actual": {"parent_should_know": actual},
                    "decision": match, "category": True, "evidence": True}

        results = [
            (case(True), [row(True, True), row(False, False)]),
            (case(False), [row(False, True), row(True, False), {"error": "timeout"}]),
        ]
        self.assertEqual(runner.aggregate_confusion_matrix(results),
                         dict(TP=1, FN=1, FP=1, TN=1, errors=1))
        self.assertEqual(runner.exit_status(results), 2)
        results[1][1].pop()
        self.assertEqual(runner.exit_status(results), 1)
        results = [(case(True), [row(True, True)]), (case(False), [row(False, True)])]
        self.assertEqual(runner.exit_status(results), 0)
        results[0][1][0]["evidence"] = False
        self.assertEqual(runner.exit_status(results), 1)


if __name__ == "__main__":
    unittest.main()
