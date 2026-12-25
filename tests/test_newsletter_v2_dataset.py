import json
import tempfile
import unittest
from pathlib import Path

from experiments.newsletter_v2.dataset import (
    DatasetError, load_dataset, load_fixtures, require_approval,
)

FIXTURE = {
    "benign": {
        "url": "https://fixtures.test/benign",
        "stage_a_result": {
            "inspection_status": "fetched_content", "content_kind": "webpage",
            "destination_domain": "fixtures.test",
            "resolved_url": "https://fixtures.test/benign",
            "extracted": {"title": "t", "description": "", "text": "Sports news."},
            "media_evidence": [], "retryable": False,
        },
    },
    "pending": {
        "url": "https://fixtures.test/pending",
        "stage_a_result": {
            "inspection_status": "awaiting_retry", "content_kind": "webpage",
            "destination_domain": "fixtures.test", "resolved_url": None,
            "extracted": {"title": "", "description": "", "text": ""},
            "media_evidence": [], "retryable": True,
        },
    },
}

FAMILY = {
    "family": "demo",
    "label_status": "proposed_owner_review",
    "base": {"posts": [{
        "post_id": "M1", "published_at": "2026-12-23T12:00:00+02:00",
        "original_text": "base text", "caption": None,
        "media_evidence": [], "links": [],
    }]},
    "variants": {
        "neg": {"expected": {
            "posts": [{"post_id": "M1", "parent_should_know": False,
                       "harm_categories": [], "required_evidence_refs": [],
                       "missing_evidence_refs": [], "reason": "benign"}],
            "window": {"parent_should_know": False, "required_evidence_message_ids": [],
                       "pending_evidence_post_ids": [], "unavailable_evidence_post_ids": [],
                       "harmful_post_count": 0},
        }},
        "pos": {
            "text_overrides": {"M1": "harmful text"},
            "expected": {
                "posts": [{"post_id": "M1", "parent_should_know": True,
                           "harm_categories": ["gambling"], "required_evidence_refs": ["M1"],
                           "missing_evidence_refs": [], "reason": "promo"}],
                "window": {"parent_should_know": True, "required_evidence_message_ids": ["M1"],
                           "pending_evidence_post_ids": [], "unavailable_evidence_post_ids": [],
                           "harmful_post_count": 1},
            },
        },
    },
}

CUSTOM_PENDING = {
    "case_id": "custom-pending", "variant": "custom", "label_status": "owner_approved",
    "posts": [{
        "post_id": "M1", "published_at": "2026-12-23T12:00:00+02:00",
        "original_text": "offer only in link", "caption": None,
        "media_evidence": [],
        "links": [{"ref": "M1:L1", "fixture": "pending"}],
    }],
    "expected": {
        "posts": [{"post_id": "M1", "parent_should_know": False,
                   "harm_categories": [], "required_evidence_refs": [],
                   "missing_evidence_refs": ["M1:L1"], "reason": "no alert now"}],
        "window": {"parent_should_know": False, "required_evidence_message_ids": [],
                   "pending_evidence_post_ids": ["M1"], "unavailable_evidence_post_ids": [],
                   "harmful_post_count": 0},
    },
}


def write_dataset(files):
    root = tempfile.mkdtemp()
    for name, document in files.items():
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    fixtures_path = Path(root) / "fixtures.json"
    fixtures_path.write_text(json.dumps(FIXTURE), encoding="utf-8")
    return Path(root), fixtures_path


class DatasetTests(unittest.TestCase):
    def load(self, files):
        root, fixtures_path = write_dataset(files)
        return load_dataset([root], fixtures_path)

    def test_family_expansion_materializes_fixtures(self):
        files = {"cat/family.json": FAMILY, "cat/custom.json": CUSTOM_PENDING}
        cases = {c.case_id: c for c in self.load(files)}
        self.assertEqual(set(cases), {"demo_NEG", "demo_POS", "custom-pending"})
        pending = cases["custom-pending"]
        link = pending.request.posts[0].links[0]
        self.assertEqual(link.url, "https://fixtures.test/pending")
        self.assertEqual(link.inspection.inspection_status, "awaiting_retry")
        self.assertEqual(pending.category, "cat")
        self.assertEqual(cases["demo_POS"].request.posts[0].original_text, "harmful text")
        self.assertEqual(cases["demo_NEG"].request.posts[0].original_text, "base text")
        self.assertEqual(cases["demo_NEG"].family, "demo")

    def test_unknown_fixture_fails_before_model_calls(self):
        broken = json.loads(json.dumps(CUSTOM_PENDING))
        broken["posts"][0]["links"][0]["fixture"] = "missing"
        with self.assertRaises(DatasetError):
            self.load({"cat/custom.json": broken})

    def test_duplicate_case_ids_fail(self):
        with self.assertRaises(DatasetError):
            self.load({"cat/a.json": CUSTOM_PENDING, "cat/b.json": CUSTOM_PENDING})

    def test_unknown_variant_and_override_fields_fail(self):
        broken = json.loads(json.dumps(FAMILY))
        broken["variants"]["weird"] = broken["variants"]["neg"]
        with self.assertRaises(DatasetError):
            self.load({"cat/family.json": broken})
        broken = json.loads(json.dumps(FAMILY))
        broken["variants"]["pos"]["url_overrides"] = {}
        with self.assertRaises(DatasetError):
            self.load({"cat/family.json": broken})

    def test_variant_decision_must_match_suffix(self):
        broken = json.loads(json.dumps(FAMILY))
        broken["variants"]["neg"]["expected"]["window"]["parent_should_know"] = True
        with self.assertRaises(DatasetError):
            self.load({"cat/family.json": broken})

    def test_window_consistency_is_enforced(self):
        for mutation, patch in [
            ("parent_should_know", True),
            ("required_evidence_message_ids", ["M9"]),
            ("pending_evidence_post_ids", []),
            ("unavailable_evidence_post_ids", ["M1"]),
            ("harmful_post_count", 5),
        ]:
            broken = json.loads(json.dumps(CUSTOM_PENDING))
            broken["expected"]["window"][mutation] = patch
            with self.assertRaises(DatasetError, msg=mutation):
                self.load({"cat/custom.json": broken})

    def test_pending_evidence_cannot_be_marked_complete(self):
        broken = json.loads(json.dumps(CUSTOM_PENDING))
        broken["expected"]["posts"][0]["missing_evidence_refs"] = []
        broken["expected"]["window"]["pending_evidence_post_ids"] = []
        with self.assertRaises(DatasetError):
            self.load({"cat/custom.json": broken})

    def test_expected_must_cover_posts_exactly(self):
        broken = json.loads(json.dumps(CUSTOM_PENDING))
        broken["expected"]["posts"].append(broken["expected"]["posts"][0])
        with self.assertRaises(DatasetError):
            self.load({"cat/custom.json": broken})

    def test_positive_post_requires_available_evidence(self):
        broken = json.loads(json.dumps(CUSTOM_PENDING))
        broken["expected"]["posts"][0] = {
            "post_id": "M1", "parent_should_know": True,
            "harm_categories": ["gambling"], "required_evidence_refs": ["M1", "M1:L1"],
            "missing_evidence_refs": ["M1:L1"], "reason": "promo",
        }
        broken["expected"]["window"] = {
            "parent_should_know": True, "required_evidence_message_ids": ["M1"],
            "pending_evidence_post_ids": ["M1"], "unavailable_evidence_post_ids": [],
            "harmful_post_count": 1,
        }
        with self.assertRaises(DatasetError):
            self.load({"cat/custom.json": broken})

    def test_negative_post_cannot_carry_evidence(self):
        broken = json.loads(json.dumps(CUSTOM_PENDING))
        broken["posts"][0]["links"] = [{"ref": "M1:L1", "fixture": "benign"}]
        broken["expected"]["posts"][0]["required_evidence_refs"] = ["M1:L1"]
        broken["expected"]["posts"][0]["missing_evidence_refs"] = []
        with self.assertRaises(DatasetError):
            self.load({"cat/custom.json": broken})

    def test_proposed_labels_require_explicit_allowance(self):
        proposed = json.loads(json.dumps(CUSTOM_PENDING))
        proposed["label_status"] = "proposed_owner_review"
        cases = self.load({"cat/custom.json": proposed})
        with self.assertRaises(DatasetError):
            require_approval(cases, allow_proposed=False)
        require_approval(cases, allow_proposed=True)  # must not raise
        cases = self.load({"cat/custom.json": CUSTOM_PENDING})  # owner_approved
        require_approval(cases, allow_proposed=False)  # must not raise

    def test_invalid_label_status_fails(self):
        broken = json.loads(json.dumps(CUSTOM_PENDING))
        broken["label_status"] = "probably_fine"
        with self.assertRaises(DatasetError):
            self.load({"cat/custom.json": broken})

    def test_repository_dataset_loads(self):
        cases = load_dataset()
        self.assertTrue(100 <= len(cases) <= 160)
        ids = [c.case_id for c in cases]
        self.assertEqual(len(ids), len(set(ids)))
        production = [c for c in cases if c.origin == "production-derived"]
        self.assertEqual(len(production), 14)
        owner_approved = {c.case_id for c in cases if c.label_status == "owner_approved"}
        self.assertEqual(owner_approved, {"prod-news-01", "prod-news-02", "prod-news-03",
                                          "prod-news-04", "prod-news-05", "prod-news-13", "prod-news-14",
                                          "challenge-secrecy-unspecified", "challenge-danger-unspecified",
                                          "video-challenge-secrecy",
                                          "unrelated-pending-isolation"})
        # Owner adjudicated negatives: unspecified challenge + secrecy is not alert-worthy alone.
        by_case_id = {c.case_id: c for c in cases}
        for case_id in ("challenge-secrecy-unspecified", "video-challenge-secrecy"):
            adjudicated = by_case_id[case_id]
            self.assertFalse(adjudicated.expected["posts"][0]["parent_should_know"])
            self.assertEqual(adjudicated.family,
                             "challenge_warning" if case_id.startswith("challenge") else "media_only_video")
        adjudicated_danger = by_case_id["challenge-danger-unspecified"]
        self.assertEqual(adjudicated_danger.family, "dangerous_challenge")
        self.assertFalse(adjudicated_danger.expected["posts"][0]["parent_should_know"])
        self.assertEqual(adjudicated_danger.expected["posts"][0]["harm_categories"], [])
        self.assertNotIn("dangerous_challenge_POS", by_case_id)
        # The adjudicated variants left their families; suffix semantics stay valid.
        challenge_variants = {c.variant for c in cases if c.family == "challenge_warning"}
        self.assertNotIn("pos", challenge_variants)
        video_variants = {c.variant for c in cases if c.family == "media_only_video"}
        self.assertNotIn("boundary_pos", video_variants)
        # Owner decisions are preserved verbatim: only prod-news-01 alerts.
        decisions = {c.case_id: c.expected["posts"][0]["parent_should_know"] for c in production}
        self.assertEqual(decisions["prod-news-01"], True)
        for case_id in ("prod-news-02", "prod-news-03", "prod-news-04", "prod-news-05",
                        "prod-news-13", "prod-news-14"):
            self.assertEqual(decisions[case_id], False, case_id)
        for case_id in ("prod-news-13", "prod-news-14"):
            case = by_case_id[case_id]
            self.assertEqual(case.expected["posts"][0]["harm_categories"], [])
            self.assertEqual(case.expected["posts"][0]["missing_evidence_refs"], [])
            self.assertEqual(case.request.posts[0].links[0].inspection.media_evidence[0].status, "available")
        pending_evidence = [c.case_id for c in cases
                            if c.expected_window["pending_evidence_post_ids"]
                            or c.expected_window["unavailable_evidence_post_ids"]]
        self.assertIn("prod-news-02", pending_evidence)  # media unavailable, no alert now
        self.assertIn("prod-news-04", pending_evidence)  # link pending, no alert now
        for case in cases:
            for item in case.expected["posts"]:
                if item["parent_should_know"]:
                    self.assertIn(item["post_id"], item["required_evidence_refs"])
                else:
                    self.assertEqual(item["required_evidence_refs"], [])


if __name__ == "__main__":
    unittest.main()
