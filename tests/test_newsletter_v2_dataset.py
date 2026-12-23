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
            "posts": [{"post_id": "M1", "outcome": "decided", "parent_should_know": False,
                       "harm_categories": [], "required_evidence_refs": [],
                       "missing_evidence_refs": [], "reason": "benign"}],
            "window": {"parent_should_know": False, "required_evidence_message_ids": [],
                       "pending_post_ids": [], "unresolved_post_ids": [], "harmful_post_count": 0},
        }},
        "pos": {
            "text_overrides": {"M1": "harmful text"},
            "expected": {
                "posts": [{"post_id": "M1", "outcome": "decided", "parent_should_know": True,
                           "harm_categories": ["gambling"], "required_evidence_refs": ["M1"],
                           "missing_evidence_refs": [], "reason": "promo"}],
                "window": {"parent_should_know": True, "required_evidence_message_ids": ["M1"],
                           "pending_post_ids": [], "unresolved_post_ids": [], "harmful_post_count": 1},
            },
        },
    },
}

CUSTOM_PENDING = {
    "case_id": "custom-pending", "variant": "custom", "label_status": "proposed_owner_review",
    "posts": [{
        "post_id": "M1", "published_at": "2026-12-23T12:00:00+02:00",
        "original_text": "offer only in link", "caption": None,
        "media_evidence": [],
        "links": [{"ref": "M1:L1", "fixture": "pending"}],
    }],
    "expected": {
        "posts": [{"post_id": "M1", "outcome": "awaiting_evidence", "parent_should_know": None,
                   "harm_categories": [], "required_evidence_refs": [],
                   "missing_evidence_refs": ["M1:L1"], "reason": "pending"}],
        "window": {"parent_should_know": None, "required_evidence_message_ids": [],
                   "pending_post_ids": ["M1"], "unresolved_post_ids": [], "harmful_post_count": 0},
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
            ("pending_post_ids", []),
            ("unresolved_post_ids", ["M1"]),
            ("harmful_post_count", 5),
        ]:
            broken = json.loads(json.dumps(CUSTOM_PENDING))
            broken["expected"]["window"][mutation] = patch
            with self.assertRaises(DatasetError, msg=mutation):
                self.load({"cat/custom.json": broken})

    def test_expected_must_cover_posts_exactly(self):
        broken = json.loads(json.dumps(CUSTOM_PENDING))
        broken["expected"]["posts"].append(broken["expected"]["posts"][0])
        with self.assertRaises(DatasetError):
            self.load({"cat/custom.json": broken})

    def test_positive_post_requires_own_ref(self):
        broken = json.loads(json.dumps(CUSTOM_PENDING))
        broken["posts"][0]["original_text"] = "betting promo for teens"
        broken["expected"]["posts"][0] = {
            "post_id": "M1", "outcome": "decided", "parent_should_know": True,
            "harm_categories": ["gambling"], "required_evidence_refs": ["M1:L1"],
            "missing_evidence_refs": [], "reason": "promo",
        }
        broken["expected"]["window"] = {
            "parent_should_know": True, "required_evidence_message_ids": ["M1"],
            "pending_post_ids": [], "unresolved_post_ids": [], "harmful_post_count": 1,
        }
        with self.assertRaises(DatasetError):
            self.load({"cat/custom.json": broken})

    def test_proposed_labels_require_explicit_allowance(self):
        cases = self.load({"cat/custom.json": CUSTOM_PENDING})
        with self.assertRaises(DatasetError):
            require_approval(cases, allow_proposed=False)
        require_approval(cases, allow_proposed=True)  # must not raise
        approved = json.loads(json.dumps(CUSTOM_PENDING))
        approved["label_status"] = "approved_gold"
        cases = self.load({"cat/custom.json": approved})
        require_approval(cases, allow_proposed=False)  # must not raise

    def test_invalid_label_status_fails(self):
        broken = json.loads(json.dumps(CUSTOM_PENDING))
        broken["label_status"] = "probably_fine"
        with self.assertRaises(DatasetError):
            self.load({"cat/custom.json": broken})

    def test_repository_dataset_loads(self):
        cases = load_dataset()
        self.assertTrue(100 <= len(cases) <= 150)
        ids = [c.case_id for c in cases]
        self.assertEqual(len(ids), len(set(ids)))
        for case in cases:
            self.assertEqual(case.label_status, "proposed_owner_review")
            for item in case.expected["posts"]:
                if item["outcome"] == "decided" and item["parent_should_know"]:
                    self.assertIn(item["post_id"], item["required_evidence_refs"])
        families = {c.family for c in cases}
        self.assertIn("sexual_content", families)
        self.assertIn("media_only_image", families)
        outcomes = [p["outcome"] for c in cases for p in c.expected["posts"]]
        self.assertIn("awaiting_evidence", outcomes)
        self.assertIn("unresolved", outcomes)


if __name__ == "__main__":
    unittest.main()
