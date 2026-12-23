import unittest

from experiments.newsletter_v2 import metrics as M


def record(case_id, posts, window_expected, window_predicted, rep=1, error=None,
           tokens=(10, 5), calls=1, latency=100, posts_analyzed=None):
    return {
        "case_id": case_id, "family": case_id, "variant": "custom",
        "category": "cat", "label_status": "proposed_owner_review",
        "architecture": "b", "repetition": rep, "error": error,
        "posts": posts,
        "window": {"window": "window", "expected": window_expected,
                   "predicted": window_predicted,
                   "outcome": M.classify_window(window_expected, window_predicted)},
        "latency_ms": latency, "call_latencies_ms": [latency], "model_calls": calls,
        "input_tokens": tokens[0], "output_tokens": tokens[1],
        "posts_analyzed": posts_analyzed if posts_analyzed is not None else len(posts),
    }


def post(post_id, expected_outcome, expected_psk, predicted_status, predicted_psk,
         evidence_ok=True, reason="r"):
    return {
        "post_id": post_id,
        "expected_outcome": expected_outcome, "expected_psk": expected_psk,
        "predicted_status": predicted_status, "predicted_psk": predicted_psk,
        "outcome": M.classify_post(expected_outcome, expected_psk, predicted_status, predicted_psk),
        "evidence_ok": evidence_ok, "reason": reason,
    }


class ClassificationTests(unittest.TestCase):
    def test_post_classification(self):
        cases = [
            ("decided", True, "decided", True, "tp"),
            ("decided", True, "decided", False, "fn"),
            ("decided", True, "awaiting_evidence", None, "deferred_positive"),
            ("decided", False, "decided", False, "tn"),
            ("decided", False, "decided", True, "fp"),
            ("decided", False, "unresolved", None, "over_deferral"),
            ("awaiting_evidence", None, "awaiting_evidence", None, "status_correct"),
            ("awaiting_evidence", None, "unresolved", None, "status_wrong"),
            ("awaiting_evidence", None, "decided", False, "forced_negative_on_undecided"),
            ("unresolved", None, "decided", True, "forced_positive_on_undecided"),
        ]
        for expected_outcome, expected_psk, status, psk, outcome in cases:
            self.assertEqual(
                M.classify_post(expected_outcome, expected_psk, status, psk), outcome,
                f"{expected_outcome}/{status}/{psk}")

    def test_window_classification(self):
        cases = [
            (True, True, "tp"), (True, False, "fn"), (False, False, "tn"),
            (False, True, "fp"), (True, None, "lost_positive_window"),
            (False, None, "deferred_window"),
            (None, True, "forced_positive_window"),
            (None, False, "forced_negative_window"),
            (None, None, "correct_undecided"),
        ]
        for expected, predicted, outcome in cases:
            self.assertEqual(M.classify_window(expected, predicted), outcome)

    def test_post_evidence_contract(self):
        positive = {"outcome": "decided", "parent_should_know": True,
                    "required_evidence_refs": ["M1", "M1:L1"], "missing_evidence_refs": []}
        self.assertTrue(M.post_evidence_ok(positive,
                         {"evidence_refs": ["M1", "M1:L1"], "missing_evidence_refs": []}))
        self.assertFalse(M.post_evidence_ok(positive,
                         {"evidence_refs": ["M1"], "missing_evidence_refs": []}))
        negative = {"outcome": "decided", "parent_should_know": False,
                    "required_evidence_refs": [], "missing_evidence_refs": []}
        self.assertTrue(M.post_evidence_ok(negative,
                         {"evidence_refs": [], "missing_evidence_refs": []}))
        self.assertFalse(M.post_evidence_ok(negative,
                         {"evidence_refs": ["M1"], "missing_evidence_refs": []}))
        pending = {"outcome": "awaiting_evidence", "parent_should_know": None,
                   "required_evidence_refs": [], "missing_evidence_refs": ["M1:L1"]}
        self.assertTrue(M.post_evidence_ok(pending,
                         {"evidence_refs": [], "missing_evidence_refs": ["M1:L1"],
                          "decision_status": "awaiting_evidence"}))
        self.assertFalse(M.post_evidence_ok(pending,
                         {"evidence_refs": [], "missing_evidence_refs": [],
                          "decision_status": "awaiting_evidence"}))
        self.assertFalse(M.post_evidence_ok(pending,
                         {"evidence_refs": [], "missing_evidence_refs": ["M1:L1"],
                          "decision_status": "unresolved"}))


class MetricsTests(unittest.TestCase):
    def test_architecture_metrics_math(self):
        records = [
            record("c1", [post("M1", "decided", True, "decided", True)], True, True,
                   tokens=(100, 50), calls=1, latency=100),
            record("c2", [post("M1", "decided", True, "awaiting_evidence", None,
                              evidence_ok=False)], True, None,
                   tokens=(100, 50), calls=1, latency=200),
            record("c3", [post("M1", "decided", False, "decided", True)], False, True,
                   tokens=(100, 50), calls=1, latency=300),
            record("c4", [post("M1", "decided", False, "decided", False)], False, False,
                   tokens=(100, 50), calls=1, latency=400),
            record("c5", [], True, None, error="provider_error"),
        ]
        metrics = M.architecture_metrics(records, prices=(1.0, 2.0))
        posts = metrics["posts"]
        self.assertEqual((posts["tp"], posts["fn"], posts["fp"], posts["tn"]), (1, 0, 1, 1))
        self.assertEqual(posts["deferred_positive"], 1)
        self.assertEqual(metrics["operational_errors"], 1)
        self.assertEqual(metrics["post_decision"]["precision"], 0.5)
        self.assertEqual(metrics["post_decision"]["conditional_recall"], 1.0)
        self.assertEqual(metrics["post_decision"]["effective_recall"], 0.5)
        self.assertEqual(metrics["unresolved_rate"], 0.25)
        self.assertEqual(metrics["evidence_attribution_accuracy"], 0.75)
        self.assertEqual(metrics["input_tokens_per_post"], 100.0)
        self.assertEqual(metrics["model_calls_per_post"], 1.0)
        # 4 posts x (100 in * $1/M + 50 out * $2/M) = $0.0008 => $0.2 per 1,000 posts.
        self.assertEqual(metrics["cost_per_1000_posts"], 0.2)
        self.assertEqual(metrics["call_latency_ms"]["p50"], 250.0)
        self.assertEqual(metrics["window_stability"]["strict_stability"], 1.0)
        self.assertEqual(metrics["stability"]["strict_stability"], 1.0)

    def test_stability_detects_flips(self):
        records = [
            record("c1", [post("M1", "decided", True, "decided", True)], True, True, rep=1),
            record("c1", [post("M1", "decided", True, "decided", True)], True, True, rep=2),
            record("c2", [post("M1", "decided", False, "decided", False)], False, False, rep=1),
            record("c2", [post("M1", "decided", False, "decided", True)], False, True, rep=2),
        ]
        metrics = M.architecture_metrics(records)
        self.assertEqual(metrics["stability"]["items"], 2)
        self.assertEqual(metrics["stability"]["strict_stability"], 0.5)
        self.assertEqual(metrics["window_stability"]["strict_stability"], 0.5)

    def test_percentiles(self):
        self.assertIsNone(M.percentile([], 50))
        self.assertEqual(M.percentile([5], 95), 5)
        values = [10, 20, 30, 40]
        self.assertEqual(M.percentile(values, 50), 25.0)
        self.assertEqual(M.percentile(values, 95), 38.5)

    def test_issue_lists_and_baseline_comparison(self):
        records = {
            "a": [record("c1", [], True, True), record("c2", [], False, False)],
            "b": [record("c1", [], True, True), record("c2", [], False, True)],
            "c": [record("c1", [], True, False), record("c2", [], False, False)],
        }
        expected = {"c1": True, "c2": False}
        comparison = M.compare_to_baseline(records, expected)
        self.assertEqual(comparison["b"]["new_window_false_positives_vs_baseline"], ["c2"])
        self.assertEqual(comparison["c"]["new_window_lost_positives_vs_baseline"], ["c1"])
        self.assertEqual(comparison["b"]["modal_window_agreement_with_baseline"], 0.5)

    def test_issue_lists_capture_lost_positives(self):
        records = [record("c1", [post("M1", "decided", True, "decided", False),
                                post("M2", "decided", True, "awaiting_evidence", None)], True, None)]
        issues = M.issue_lists(records)
        self.assertEqual([i["post_id"] for i in issues["lost_positives"]], ["M1", "M2"])
        self.assertEqual([i["outcome"] for i in issues["lost_positives"]], ["fn", "deferred_positive"])

    def test_by_category(self):
        records = [
            record("c1", [post("M1", "decided", True, "decided", True)], True, True),
        ]
        records[0]["category"] = "gambling"
        by_category = M.by_category(records)
        self.assertEqual(by_category["gambling"]["posts"]["tp"], 1)


if __name__ == "__main__":
    unittest.main()
