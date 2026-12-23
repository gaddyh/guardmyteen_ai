import unittest

from experiments.newsletter_v2 import metrics as M


def record(case_id, posts, window_expected, window_predicted, rep=1, error=None,
           tokens=(10, 5), calls=1, latency=100, posts_analyzed=None, expected_posts=None):
    return {
        "case_id": case_id, "family": case_id, "variant": "custom",
        "category": "cat", "label_status": "proposed_owner_review",
        "architecture": "b", "repetition": rep, "error": error,
        "posts": posts, "expected_posts": expected_posts or [],
        "window": {"window": "window", "expected": window_expected,
                   "predicted": window_predicted,
                   "outcome": M.classify_window(window_expected, window_predicted)},
        "latency_ms": latency, "call_latencies_ms": [latency], "model_calls": calls,
        "input_tokens": tokens[0], "output_tokens": tokens[1],
        "posts_analyzed": posts_analyzed if posts_analyzed is not None else len(posts),
    }


def post(post_id, expected_psk, predicted_psk, evidence_status="sufficient",
         evidence_ok=True, reason="r"):
    outcome = M.classify_post(expected_psk, predicted_psk, evidence_status)
    return {
        "post_id": post_id,
        "expected_psk": expected_psk, "predicted_psk": predicted_psk,
        "evidence_status": evidence_status,
        "outcome": outcome,
        "decision_ok": outcome in ("tp", "tn"),
        "evidence_ok": evidence_ok, "reason": reason,
    }


class ClassificationTests(unittest.TestCase):
    def test_post_classification(self):
        cases = [
            (True, True, "sufficient", "tp"),
            (True, True, "pending", "tp"),
            (True, False, "sufficient", "fn"),
            (True, False, "pending", "deferred_positive"),
            (True, False, "unavailable", "unresolved_positive"),
            (False, False, "sufficient", "tn"),
            (False, False, "pending", "tn"),
            (False, True, "sufficient", "fp"),
            (False, True, "pending", "fp"),
        ]
        for expected, predicted, status, outcome in cases:
            self.assertEqual(M.classify_post(expected, predicted, status), outcome,
                             f"{expected}/{predicted}/{status}")

    def test_window_classification(self):
        for expected, predicted, outcome in [
            (True, True, "tp"), (True, False, "fn"), (False, False, "tn"), (False, True, "fp"),
        ]:
            self.assertEqual(M.classify_window(expected, predicted), outcome)

    def test_error_classification(self):
        self.assertEqual(M.classify_error("Contract violation: results must cover"), "contract")
        self.assertEqual(M.classify_error("OpenAI HTTP 500"), "upstream")
        self.assertEqual(M.classify_error("Analysis deadline exceeded"), "upstream")
        self.assertIsNone(M.classify_error(None))

    def test_post_evidence_contract(self):
        positive = {"parent_should_know": True, "required_evidence_refs": ["M1", "M1:L1"]}
        self.assertTrue(M.post_evidence_ok(positive, {"evidence_refs": ["M1", "M1:L1"]}))
        self.assertFalse(M.post_evidence_ok(positive, {"evidence_refs": ["M1"]}))
        negative = {"parent_should_know": False, "required_evidence_refs": []}
        self.assertTrue(M.post_evidence_ok(negative, {"evidence_refs": []}))
        self.assertFalse(M.post_evidence_ok(negative, {"evidence_refs": ["M1"]}))


class MetricsTests(unittest.TestCase):
    def test_architecture_metrics_math(self):
        records = [
            record("c1", [post("M1", True, True)], True, True,
                   tokens=(100, 50), calls=1, latency=100),
            record("c2", [post("M1", True, False, evidence_status="pending",
                              evidence_ok=False)], True, False,
                   tokens=(100, 50), calls=1, latency=200),
            record("c3", [post("M1", False, True)], False, True,
                   tokens=(100, 50), calls=1, latency=300),
            record("c4", [post("M1", False, False)], False, False,
                   tokens=(100, 50), calls=1, latency=400),
            record("c5", [], True, None, error="OpenAI transport error: ConnectError",
                   expected_posts=[{"post_id": "M1", "parent_should_know": True}]),
        ]
        metrics = M.architecture_metrics(records, prices=(1.0, 2.0))
        posts = metrics["posts"]
        self.assertEqual((posts["tp"], posts["tn"], posts["fp"], posts["fn"]), (1, 1, 1, 0))
        self.assertEqual(posts["deferred_positive"], 1)
        self.assertEqual(metrics["operational_failures"]["total"], 1)
        self.assertEqual(metrics["operational_failures"]["upstream"], 1)
        self.assertEqual(metrics["operational_failures"]["expected_positive_posts_lost"], 1)
        self.assertEqual(metrics["post_decision"]["precision"], 0.5)
        # Conditional recall excludes the operational failure; effective recall includes it.
        self.assertEqual(metrics["post_decision"]["conditional_recall"], 0.5)
        self.assertEqual(metrics["post_decision"]["effective_recall"], 0.3333)
        self.assertEqual(metrics["pending_evidence_posts"], 1)
        self.assertEqual(metrics["pending_evidence_decision_accuracy"], 0.0)
        self.assertEqual(metrics["evidence_attribution_accuracy"], 0.75)
        self.assertEqual(metrics["input_tokens_per_post"], 100.0)
        # 4 posts x (100 in * $1/M + 50 out * $2/M) => $0.2 per 1,000 posts.
        self.assertEqual(metrics["cost_per_1000_posts"], 0.2)
        self.assertEqual(metrics["call_latency_ms"]["p50"], 250.0)
        self.assertEqual(metrics["stability"]["strict_stability"], 1.0)

    def test_contract_errors_classified(self):
        records = [record("c1", [], True, None, error="Contract violation: duplicate evidence refs",
                          expected_posts=[])]
        metrics = M.architecture_metrics(records)
        self.assertEqual(metrics["operational_failures"]["contract"], 1)
        self.assertEqual(metrics["operational_failures"]["upstream"], 0)

    def test_stability_detects_flips(self):
        records = [
            record("c1", [post("M1", True, True)], True, True, rep=1),
            record("c1", [post("M1", True, True)], True, True, rep=2),
            record("c2", [post("M1", False, False)], False, False, rep=1),
            record("c2", [post("M1", False, True)], False, True, rep=2),
        ]
        metrics = M.architecture_metrics(records)
        self.assertEqual(metrics["stability"]["items"], 2)
        self.assertEqual(metrics["stability"]["strict_stability"], 0.5)

    def test_percentiles(self):
        self.assertIsNone(M.percentile([], 50))
        self.assertEqual(M.percentile([5], 95), 5)
        values = [10, 20, 30, 40]
        self.assertEqual(M.percentile(values, 50), 25.0)
        self.assertEqual(M.percentile(values, 95), 38.5)

    def test_issue_lists_capture_failures(self):
        records = [
            record("c1", [post("M1", True, False),
                          post("M2", True, False, evidence_status="pending")], True, False),
            record("c2", [post("M1", False, True)], False, True),
            record("c3", [], True, None, error="OpenAI HTTP 429"),
        ]
        issues = M.issue_lists(records)
        self.assertEqual([i["post_id"] for i in issues["lost_positives"]], ["M1", "M2"])
        self.assertEqual([i["outcome"] for i in issues["lost_positives"]],
                         ["fn", "deferred_positive"])
        self.assertEqual(len(issues["false_positives"]), 1)
        self.assertEqual(issues["operational_failures"][0]["kind"], "upstream")

    def test_by_category(self):
        records = [record("c1", [post("M1", True, True)], True, True)]
        records[0]["category"] = "gambling"
        by_category = M.by_category(records)
        self.assertEqual(by_category["gambling"]["posts"]["tp"], 1)

    def test_before_after_comparison(self):
        before = [
            record("c1", [post("M1", False, False)], False, False, rep=1),
            record("c2", [post("M1", False, True)], False, True, rep=1),
            record("c3", [post("M1", False, False)], False, False, rep=1),
        ]
        after = [
            record("c1", [post("M1", False, False)], False, False, rep=1),
            record("c2", [post("M1", False, False)], False, False, rep=1),
            record("c3", [post("M1", False, True)], False, True, rep=1),
        ]
        result = M.before_after_comparison(before, after)
        self.assertEqual([r["case_id"] for r in result["regressions"]], ["c3"])
        self.assertEqual([i["case_id"] for i in result["improvements"]], ["c2"])
        self.assertEqual(result["cases_compared"], 3)

    def test_before_after_comparison_skips_unshared_cases(self):
        before = [record("shared", [post("M1", False, False)], False, False, rep=1)]
        after = [
            record("shared", [post("M1", False, False)], False, False, rep=1),
            record("new-case", [post("M1", False, True)], False, True, rep=1),
        ]
        result = M.before_after_comparison(before, after, shared_cases={"shared"})
        self.assertEqual(result["regressions"], [])
        self.assertEqual(result["cases_compared"], 1)


if __name__ == "__main__":
    unittest.main()
