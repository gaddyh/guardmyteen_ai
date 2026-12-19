import csv
import tempfile
import unittest
from pathlib import Path

from experiments.replay_informational import InformationalDecision, Decision, select_cases


class InformationalExperimentTest(unittest.TestCase):
    def test_only_schema_delta(self):
        baseline = Decision.model_json_schema()
        candidate = InformationalDecision.model_json_schema()
        self.assertEqual(candidate["properties"].pop("informational_only")["type"], "boolean")
        candidate["required"].remove("informational_only")
        self.assertEqual(candidate, baseline)

    def test_csv_selection_is_one_based_and_rejects_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rows.csv"
            with p.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerows([["evaluation_id"], ["a"], ["b"]])
            self.assertEqual(select_cases(p, [2], [1]), [(2, True, "b"), (1, False, "a")])
            with self.assertRaises(ValueError):
                select_cases(p, [1], [1])
            with self.assertRaises(ValueError):
                select_cases(p, [0], [2])


if __name__ == "__main__":
    unittest.main()
