"""Offline A/R experiment checks; no provider calls."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.optimization.dataset import load_items
from experiments.optimization.run_ab import main, prompts, RELEVANCE
from experiments.optimization.run_gepa import decode_input
from guardmyteen_ai.engine import ANALYZERS

CASES = Path(__file__).resolve().parents[1] / "experiments" / "cases"


class GroupRelevanceTests(unittest.TestCase):
    def test_exact_one_sentence_and_group_roundtrip(self):
        a, r = prompts("relevance")
        self.assertEqual(a, ANALYZERS["group"].PROMPT)
        self.assertEqual(r, a + RELEVANCE + "\n")
        items = load_items([CASES], "group")
        self.assertEqual({i.involvement for i in items}, {"none", "indirect", "direct"})
        for i in items:
            self.assertNotIn("involvement", json.loads(i.conversation))
            self.assertNotIn("involvement", json.loads(i.conversation)["context"])
            self.assertEqual(decode_input(i.conversation).context.chat_type, "group")

    def test_comparison_reports_involvement_and_new_fn(self):
        a, r = prompts("relevance")
        order = []

        def fake(items, prompt, model, key, *, include_details):
            self.assertTrue(include_details)
            order.append(prompt)
            rows = {}
            for i in items:
                positive = i.expected["parent_should_know"]
                label = ("TP" if prompt == a else "FN") if positive else ("FP" if prompt == a else "TN")
                rows[i.key] = {"label": label, "evidence_ok": True, "reason": "mock"}
            return rows

        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "ar"
            with patch.dict("os.environ", OPENAI_MODEL="fake", OPENAI_API_KEY="fake"), \
                 patch("experiments.optimization.run_ab.assess", side_effect=fake), \
                 redirect_stdout(StringIO()):
                self.assertEqual(main(["--experiment", "relevance", "--repeats", "2",
                                       "--cases", str(CASES), "--output", str(output)]), 0)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual((output / "baseline.txt").read_text(), a)
            self.assertEqual((output / "candidate.txt").read_text(), r)
        self.assertEqual(order, [a, r, r, a])
        self.assertEqual(report["channel"], "group")
        gold = report["gold"]
        self.assertEqual(set(gold["by_involvement"]), {"none", "indirect", "direct"})
        for arm in ("baseline", "candidate"):
            for label in ("TP", "FN", "FP", "TN", "errors"):
                self.assertEqual(sum(g[arm][label] for g in gold["by_involvement"].values()),
                                 gold[arm][label])
        self.assertEqual(len(gold["new_false_negatives"]), gold["baseline"]["TP"])
        self.assertFalse(gold["passes_safety_gate"])


if __name__ == "__main__":
    unittest.main()
