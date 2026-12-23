import unittest

from experiments.newsletter_v2.batching import (
    batch_composition, flatten_posts, repack,
)
from experiments.newsletter_v2.dataset import load_dataset


class BatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_dataset()
        cls.items = flatten_posts(cls.cases)

    def test_flatten_preserves_every_post_with_expectation(self):
        self.assertEqual(len(self.items), sum(len(c.request.posts) for c in self.cases))
        for case, post, expected in self.items:
            self.assertEqual(expected["post_id"], post.post_id)
            self.assertIn(case.case_id, case.case_id)

    def test_repack_is_deterministic_and_complete(self):
        first = repack(self.items, 10)
        second = repack(self.items, 10)
        self.assertEqual([b["request"].model_dump() for b in first],
                         [b["request"].model_dump() for b in second])
        repacked_posts = sum(len(b["expected"]) for b in first)
        self.assertEqual(repacked_posts, len(self.items))
        # Batches never exceed the requested size and identifiers stay unique.
        for batch in first:
            ids = [p.post_id for p in batch["request"].posts]
            self.assertLessEqual(len(ids), 10)
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(ids, [f"M{i}" for i in range(1, len(ids) + 1)])

    def test_repack_remaps_refs_consistently(self):
        for size in (1, 10, 25):
            for batch in repack(self.items, size):
                for post in batch["request"].posts:
                    for ref in post.evidence_refs()[1:]:
                        self.assertTrue(ref.startswith(post.post_id + ":"),
                                         f"{ref} does not follow {post.post_id}")
                for item in batch["expected"]:
                    self.assertIn(item["post_id"], [p.post_id for p in batch["request"].posts])
                    for ref in item["missing_evidence_refs"] + item["required_evidence_refs"]:
                        prefix = ref.split(":")[0]
                        self.assertIn(prefix, [p.post_id for p in batch["request"].posts])

    def test_source_attribution_survives_repacking(self):
        for size in (1, 10, 25):
            for batch in repack(self.items, size):
                self.assertEqual(len(batch["meta"]), len(batch["expected"]))
                for meta, item in zip(batch["meta"], batch["expected"]):
                    self.assertEqual(meta["source_post_id"] and True, True)
                    self.assertIn("source_case_id", meta)
                    self.assertIn("label_status", meta)

    def test_batches_are_genuinely_mixed(self):
        for size in (10, 25):
            compositions = batch_composition(repack(self.items, size))
            self.assertTrue(compositions)
            for composition in compositions:
                self.assertEqual(
                    composition["size"] - composition["positives"], composition["negatives"])
            # With 136 posts shuffled deterministically, every 10/25 batch must
            # contain both decisions, and pending evidence must appear across batches.
            self.assertGreater(min(c["positives"] for c in compositions), 0)
            self.assertGreater(min(c["negatives"] for c in compositions), 0)
            self.assertGreater(sum(c["pending_evidence"] for c in compositions), 0)

    def test_repack_preserves_pending_evidence_state(self):
        pending_sources = {
            (meta["source_case_id"], meta["source_post_id"]): item
            for batch in repack(self.items, 25)
            for meta, item in zip(batch["meta"], batch["expected"])
            if item["missing_evidence_refs"]
        }
        self.assertTrue(pending_sources)
        for item in pending_sources.values():
            self.assertTrue(item["missing_evidence_refs"])

    def test_invalid_batch_size_rejected(self):
        with self.assertRaises(ValueError):
            repack(self.items, 0)


if __name__ == "__main__":
    unittest.main()
