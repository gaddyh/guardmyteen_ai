import csv
import tempfile
import unittest
from pathlib import Path

from experiments.replay_informational import Decision, SCHEMAS, select_cases, expected_flag, routes_to_concern


class InformationalExperimentTest(unittest.TestCase):
    def test_only_schema_delta(self):
        baseline = Decision.model_json_schema()
        for field, schema in SCHEMAS.items():
            with self.subTest(field=field):
                candidate = schema.model_json_schema()
                self.assertEqual(candidate["properties"].pop(field)["type"], "boolean")
                candidate["required"].remove(field)
                self.assertEqual(candidate, baseline)

    def test_expected_polarity_and_gate(self):
        for field in SCHEMAS:
            for informational in (True, False):
                flag = expected_flag(field, informational)
                self.assertEqual(flag, informational if field == "informational_only" else not informational)
                self.assertEqual(routes_to_concern(field, {"parent_should_know": True, field: flag}),
                                 not informational)
                self.assertFalse(routes_to_concern(field, {"parent_should_know": False, field: flag}))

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
