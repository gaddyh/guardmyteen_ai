import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

from experiments.optimization.run_heldout import load_review_items, main
from experiments.optimization.run_abc import three_prompts


class HeldoutComparisonTests(unittest.TestCase):
    def test_pending_review_copy(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "pending.json"
            original = {"case_id": "HO01", "request": {"context": {"chat_type": "private"}},
                        "expected": None, "proposed_expected": {"parent_should_know": False}}
            path.write_text(json.dumps(original))
            def fake(paths, channel):
                self.assertEqual(channel, "private")
                data = json.loads(next(paths[0].glob("*.json")).read_text())
                return data["expected"]
            with patch("experiments.optimization.run_heldout.load_items", side_effect=fake):
                self.assertEqual(load_review_items(directory, provisional=True), original["proposed_expected"])
                self.assertIsNone(load_review_items(directory))
            self.assertEqual(json.loads(path.read_text()), original)

    def test_only_heldout_is_evaluated(self):
        def item(key, expected):
            return SimpleNamespace(key=key, family=key, conversation=key,
                                   expected={"parent_should_know": expected})
        gold = [item("gold", True)]
        heldout = [item("HO01", False), item("HO09", True)]
        p = three_prompts()
        order = []
        def fake(items, prompt, model, key, *, include_details):
            self.assertEqual(items, heldout)
            self.assertTrue(include_details)
            order.append("A" if prompt == p["A"] else "C")
            self.assertIn(prompt, [p["A"], p["C"]])
            return {i.key: {"label": "TP" if i.expected["parent_should_know"] else "TN",
                            "evidence_ok": True, "reason": "test"} for i in items}
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"OPENAI_MODEL": "fake", "OPENAI_API_KEY": "fake"}), \
                patch("experiments.optimization.run_heldout.load_items", return_value=gold), \
                patch("experiments.optimization.run_heldout.load_review_items", return_value=heldout), \
                patch("experiments.optimization.run_heldout.assess", side_effect=fake), redirect_stdout(StringIO()):
            output = Path(tmp) / "out"
            self.assertEqual(main(["--output", str(output), "--provisional-labels"]), 0)
            self.assertEqual(order, list("ACCAAC"))
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["student_calls"], 12)
            self.assertEqual(report["cases"], 2)
            self.assertEqual(report["label_status"], "provisional")
            self.assertNotEqual(report["gold_sha256"], report["heldout_sha256"])
            self.assertFalse(report["heldout"]["paired_comparisons"]["A->C"]["passes_safety_gate"])
            self.assertEqual((output / "C.txt").read_text(), p["C"])
