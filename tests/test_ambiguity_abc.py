import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

from experiments.optimization.run_abc import three_prompts, evaluate, main, MEANING_FIRST
from experiments.optimization.run_ab import prompts
from experiments.optimization.dataset import load_items

CASES = Path(__file__).resolve().parents[1] / "experiments" / "cases"


class AmbiguityABCTests(unittest.TestCase):
    def test_prompts_are_isolated(self):
        p = three_prompts()
        self.assertEqual((p["A"], p["B"]), prompts("ambiguity"))
        self.assertEqual(p["C"], p["A"] + MEANING_FIRST + "\n")

    def test_balanced_order_and_safety_gate(self):
        items = load_items([CASES], "private")
        p = three_prompts()
        order = []
        def fake(items, prompt, model, key, *, include_details):
            arm = next(k for k, v in p.items() if v == prompt)
            order.append(arm)
            self.assertTrue(include_details)
            return {i.key: {"label": ("FN" if arm == "C" and i.family == "ED01" else "TP")
                            if i.expected["parent_should_know"] else ("FP" if arm == "A" else "TN"),
                            "evidence_ok": True, "reason": "test", "evidence_message_ids": []}
                    for i in items}
        with redirect_stdout(StringIO()):
            report = evaluate(items, p, "fake", "fake", 3, assess=fake)
        self.assertEqual(order, list("ABCBCACAB"))
        self.assertEqual(report["summary"]["B"]["TP"], 87)
        self.assertEqual(report["summary"]["B"]["TN"], 81)
        self.assertTrue(report["paired_comparisons"]["A->B"]["passes_safety_gate"])
        self.assertFalse(report["paired_comparisons"]["B->C"]["passes_safety_gate"])
        self.assertEqual(len(report["paired_comparisons"]["B->C"]["new_false_negatives"]), 6)

    def test_cli_artifacts(self):
        def fake(items, prompt, model, key, *, include_details):
            return {i.key: {"label": "TP" if i.expected["parent_should_know"] else "TN",
                            "evidence_ok": True, "reason": "test", "evidence_message_ids": []}
                    for i in items}
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"OPENAI_MODEL":"fake", "OPENAI_API_KEY":"fake"}), \
                patch("experiments.optimization.run_abc.assess", side_effect=fake) as mock, redirect_stdout(StringIO()):
            output = Path(tmp) / "out"
            self.assertEqual(main(["--repeats", "1", "--output", str(output)]), 0)
            self.assertEqual(mock.call_count, 3)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["student_calls"], 168)
            self.assertEqual(report["gold"]["summary"]["C"]["FN"], 0)
            for arm, prompt in three_prompts().items():
                self.assertEqual((output / f"{arm}.txt").read_text(), prompt)
