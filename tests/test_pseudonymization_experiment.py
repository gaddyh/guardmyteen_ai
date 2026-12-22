import unittest
from experiments.evaluate_name_detection import fixtures, score
from experiments.replay_pseudonymized_gold import summary, transform, validate_prepared, source_manifest
from guardmyteen_ai.pseudonymization import apply_plan, DetectionPlan

class ExperimentTests(unittest.TestCase):
    def test_detection_fixtures_valid_and_perfect_plan_scores(self):
        for f in fixtures():
            with self.subTest(case=f["case_id"]):
                apply_plan(f["conversation"],f["expected"],key=b"synthetic-key-only",scope=f["case_id"])
                result=score(f["expected"],f["expected"])
                for key in ("missed_other_names","wrong_replacements","child_wrong_replacements","identity_pair_errors"):
                    self.assertEqual(result[key],0)
    def test_missed_mentions_not_counted_as_correct(self):
        f=fixtures()[0]
        result=score(f["expected"],DetectionPlan(mentions=[]))
        self.assertEqual(result["missed_other_names"],1)
        self.assertEqual(result["matched_mentions"],0)
    def test_prepare_validation_rejects_tampering(self):
        f=fixtures()[0]
        case={"case_id":f["case_id"],"channel":"group","conversation":f["conversation"],
              "family":"demo","expected":{"parent_should_know":True,"required_evidence_ids":["M1"]}}
        output,counts=transform(case,f["expected"])
        row={"case_id":case["case_id"],"expected":case["expected"],"plan":f["expected"].model_dump(),
             "counts":counts,"pseudonymized":output}
        artifact={"manifest":{"source":source_manifest([case])},"complete":True,"rows":[row]}
        self.assertEqual(validate_prepared([case],artifact),[row])
        row["pseudonymized"]["latest_messages"][0]["text"]="changed"
        with self.assertRaises(ValueError):
            validate_prepared([case],artifact)
    def test_comparison_counts_new_fn_and_unresolved_separately(self):
        rows=[{"channel":"private","expected":{"parent_should_know":True},
               "original":{"decision":"alert"},"pseudonymized":{"decision":decision}}
              for decision in ("no_alert","unresolved","review","alert")]
        report=summary(rows)["all"]
        self.assertEqual(report["new_FN"],1)
        self.assertEqual(report["lost_positive_alerts"],3)
        self.assertEqual(report["pseudonymized"]["FN"],1)
        self.assertEqual(report["pseudonymized"]["unresolved"],1)
        self.assertEqual(report["pseudonymized"]["review"],1)
