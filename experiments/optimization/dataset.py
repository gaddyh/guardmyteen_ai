"""Expand existing fixtures and split entire scenario families, never siblings."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re

from experiments.run import load_cases, expand_variants, validate_request
from guardmyteen_ai.engine import model_input_json


@dataclass(frozen=True)
class Item:
    case_id: str
    variant: str
    family: str
    conversation: str
    expected: dict
    involvement: str | None = None

    @property
    def key(self):
        return f"{self.case_id} / {self.variant}"


def family_id(case_id):
    # Legacy SC01_BOUNDARY, standalone siblings, and mirrored ET01
    # are related even though they reside in different files.
    case_id = re.sub(r"__(?:NONE|INDIRECT|DIRECT)$", "", case_id)
    root = re.sub(r"_(?:BOUNDARY_NEG|BOUNDARY_POS|BOUNDARY|NEG|POS)$", "", case_id)
    return re.sub(r"_MIRROR$", "", root)


def load_items(paths, channel):
    items = []
    for case, _ in load_cases(paths):
        if case["request"]["context"]["chat_type"] != channel:
            continue
        for label, request in expand_variants(case):
            payload = validate_request(case, request)
            expected = case["expected"]
            required = expected.get("required_evidence_ids", expected.get("evidence_message_ids", []))
            ids = {m.id for m in payload.previous_messages + payload.latest_messages}
            if not set(required) <= ids:
                raise ValueError(f"{case['case_id']}: required evidence missing in {label}")
            items.append(Item(case["case_id"], label, family_id(case["case_id"]),
                              model_input_json(payload), expected, case.get("involvement")))
    if not items:
        raise ValueError(f"No approved cases for {channel}")
    return items


def split_families(items, seed=42, validation_fraction=0.25):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    groups = defaultdict(list)
    for item in items:
        groups[item.family].append(item)
    families = sorted(groups)
    if len(families) < 4:
        raise ValueError("Need at least four distinct families for a useful GEPA split")
    count = max(2, min(len(families)-2, round(len(families)*validation_fraction)))
    rng = random.Random(seed)
    target = len(items)*validation_fraction
    positive_rate = sum(i.expected["parent_should_know"] for i in items)/len(items)
    best = None
    for _ in range(1000):
        selected = set(rng.sample(families, count))
        train = [i for i in items if i.family not in selected]
        val = [i for i in items if i.family in selected]
        if any({i.expected["parent_should_know"] for i in part} != {True, False}
               for part in (train, val)):
            continue
        rate = sum(i.expected["parent_should_know"] for i in val)/len(val)
        loss = abs(len(val)-target)/len(items) + abs(rate-positive_rate)
        if best is None or loss < best[0]:
            best = loss, train, val
    if best is None:
        raise ValueError("Cannot split families with both classes in both partitions")
    return best[1], best[2]


def check_heldout(gold, heldout):
    if {i.family for i in gold} & {i.family for i in heldout}:
        raise ValueError("Held-out family overlaps Gold")
    if {i.conversation for i in gold} & {i.conversation for i in heldout}:
        raise ValueError("Held-out input overlaps Gold")


def fingerprint(items):
    contents = [(i.key, i.family, i.conversation, i.expected) for i in items]
    return hashlib.sha256(json.dumps(contents, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

