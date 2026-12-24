import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.evaluate_production_identity_gold import (
    check_reference_plans, load_dataset, pair_summary,
)


class IdentityContrastGoldTests(unittest.TestCase):
    def test_all_pairs_transform_as_expected(self):
        path = Path(__file__).resolve().parents[1] / "datasets/identity/identity_contrast_pairs_v1.json"
        data = load_dataset(path)
        self.assertEqual(len(data["cases"]), 60)
        self.assertEqual(data["source"]["contrast_pair_count"], 30)
        with patch("builtins.print"):
            self.assertEqual(check_reference_plans(data), 0)

    def test_pair_score_requires_both_sides_in_each_repetition(self):
        records = [
            dict(rep=1, pair_id="a", passed=True),
            dict(rep=1, pair_id="a", passed=True),
            dict(rep=1, pair_id="b", passed=True),
            dict(rep=1, pair_id="b", passed=False),
            dict(rep=2, pair_id="a", passed=True),
        ]
        self.assertEqual(pair_summary(records), {"pairs": 3, "both_passed": 1})
