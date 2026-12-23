"""Deterministic post repacking for the batch-size experiment.

The dataset's cases hold one to three posts each; production batches will
hold more. To measure architecture B at batch sizes 1, 10 and 25 on
genuinely mixed content, all dataset posts are flattened, deterministically
interleaved (positives and negatives spread proportionally so every large
batch contains both), chunked into batches of the requested size and
renumbered (post ``M1``..``Mk`` within each batch, link/media refs remapped
with the post prefix). Per-post expectations are remapped alongside, so the
same underlying posts are evaluated at every batch size and outcomes can be
compared per source post.

Posts stay independent: repacking changes only identifiers, never content
or evidence.
"""
import random
import re

from guardmyteen_ai.newsletter_v2.contracts import NewsletterV2Request, Post

SHUFFLE_SEED = 42


def flatten_posts(cases):
    """Flatten cases into (case, post, expected_item) tuples in dataset order."""
    items = []
    for case in cases:
        for post, expected in zip(case.request.posts, case.expected["posts"]):
            items.append((case, post, expected))
    return items


def _remap_ref(ref, old_id, new_id):
    if ref == old_id:
        return new_id
    return re.sub(rf"^{re.escape(old_id)}:", f"{new_id}:", ref, count=1)


def _mixed_order(items, seed=SHUFFLE_SEED):
    """Deterministically interleave positives and negatives proportionally.

    Each decision group is shuffled with a fixed seed and spread evenly
    across the sequence (merge by even spacing), so every batch of ten or
    more posts contains both decisions; pending-evidence posts ride along
    inside the groups. Item order is fully deterministic.
    """
    groups = {True: [], False: []}
    for case, post, expected in items:
        groups[bool(expected["parent_should_know"])].append((case, post, expected))
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    total = len(items)
    keyed = []
    for decision, group in groups.items():
        if not group:
            continue
        for index, item in enumerate(group):
            keyed.append((index * total / len(group), decision, item))
    keyed.sort(key=lambda entry: entry[0])
    return [item for _, _, item in keyed]


def repack(items, batch_size, seed=SHUFFLE_SEED):
    """Interleave, chunk and renumber posts; expectations follow their posts."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    ordered = _mixed_order(items, seed)
    batches = []
    for start in range(0, len(ordered), batch_size):
        chunk = ordered[start:start + batch_size]
        posts, expecteds, meta = [], [], []
        for position, (case, post, expected) in enumerate(chunk, start=1):
            new_id = f"M{position}"
            dump = post.model_dump()
            dump["post_id"] = new_id
            dump["links"] = [{**link, "ref": _remap_ref(link["ref"], post.post_id, new_id)}
                             for link in dump["links"]]
            dump["media_evidence"] = [{**media, "ref": _remap_ref(media["ref"], post.post_id, new_id)}
                                      for media in dump["media_evidence"]]
            posts.append(dump)
            expecteds.append({
                **expected,
                "post_id": new_id,
                "required_evidence_refs": [_remap_ref(ref, post.post_id, new_id)
                                           for ref in expected.get("required_evidence_refs", [])],
                "missing_evidence_refs": [_remap_ref(ref, post.post_id, new_id)
                                          for ref in expected.get("missing_evidence_refs", [])],
            })
            meta.append({
                "source_case_id": case.case_id, "source_post_id": post.post_id,
                "category": case.category, "family": case.family,
                "label_status": case.label_status,
            })
        request = NewsletterV2Request(request_id=f"batch-{len(batches) + 1}-size-{batch_size}",
                                      posts=[Post.model_validate(post) for post in posts])
        batches.append({"request": request, "expected": expecteds, "meta": meta})
    return batches


def batch_composition(batches):
    """Verify and summarize how mixed the generated batches are."""
    compositions = []
    for batch in batches:
        positives = sum(1 for item in batch["expected"] if item["parent_should_know"])
        pending = sum(1 for item in batch["expected"] if item["missing_evidence_refs"])
        compositions.append({
            "size": len(batch["expected"]),
            "positives": positives,
            "negatives": len(batch["expected"]) - positives,
            "pending_evidence": pending,
        })
    return compositions
