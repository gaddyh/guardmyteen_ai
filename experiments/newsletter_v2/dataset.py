"""Newsletter V2 gold dataset loading, expansion and validation (v0.2).

Dataset layout:

    experiments/newsletter_v2/fixtures/link_fixtures.json
        Deterministic Echo-supplied link inspection fixtures. Fixture URLs
        are synthetic (``fixtures.test``) and are never fetched.

    experiments/newsletter_v2/cases/<category>/<family>.json
        One scenario family per file: a ``base`` post window plus variants
        (``neg`` / ``boundary_neg`` / ``pos`` / ``boundary_pos``), each with
        its own full ``expected`` block. Variants patch the base posts via
        ``text_overrides`` / ``caption_overrides`` / ``link_overrides`` /
        ``media_overrides``; they never add or remove posts. Standalone
        custom cases are single JSON documents (or ``cases`` lists) with
        ``posts`` directly.

Expected format (v0.2): the current notification decision
(``parent_should_know``) is separated from evidence availability. Per post:
``parent_should_know`` (bool), ``harm_categories``,
``required_evidence_refs`` (must be available evidence justifying an
alert), ``missing_evidence_refs`` (must equal the refs the loader derives
from the supplied retrieval states) and a ``reason`` rubric. Windows carry
the OR over decisions, the positive post IDs and the pending/unavailable
evidence post lists. Owner-approved production cases carry
``label_status: owner_approved``; everything else remains
``proposed_owner_review`` and is never silently promoted.

The loader materializes link fixtures into per-post inspection records and
fails before any model call on structural problems.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

from guardmyteen_ai.newsletter_v2.contracts import (
    NewsletterV2Request, available_evidence_refs, evidence_state,
)

ROOT = Path(__file__).resolve().parent
FIXTURES_PATH = ROOT / "fixtures" / "link_fixtures.json"
CASES_DIR = ROOT / "cases"

VARIANT_DECISIONS = {"neg": False, "boundary_neg": False, "pos": True, "boundary_pos": True}
LABEL_STATUSES = ("proposed_owner_review", "owner_approved", "approved_gold")
APPROVED_LABEL_STATUSES = frozenset({"owner_approved", "approved_gold"})
HARM_CATEGORIES = ("sexual_content", "self_harm", "dangerous_challenge", "extreme_violence",
                   "drug_solicitation", "gambling", "scam")
OVERRIDE_FIELDS = {"text_overrides", "caption_overrides", "link_overrides", "media_overrides", "expected"}


class DatasetError(ValueError):
    """Structural dataset problem; raised before any model call."""


@dataclass(frozen=True)
class Case:
    case_id: str
    family: str
    variant: str
    category: str
    origin: str
    label_status: str
    request: NewsletterV2Request
    expected: dict
    notes: str = ""

    @property
    def expected_window(self) -> dict:
        return self.expected["window"]

    def expected_posts(self) -> dict:
        return {post["post_id"]: post for post in self.expected["posts"]}


def load_fixtures(path=FIXTURES_PATH) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not document:
        raise DatasetError("Link fixture file must be a nonempty object")
    for fixture_id, fixture in document.items():
        if not isinstance(fixture, dict) or set(fixture) - {"url", "stage_a_result", "source"}:
            raise DatasetError(f"Unknown fields in link fixture {fixture_id}")
        if not isinstance(fixture.get("url"), str) or not fixture["url"].strip():
            raise DatasetError(f"Link fixture {fixture_id} requires a url")
        if not isinstance(fixture.get("stage_a_result"), dict):
            raise DatasetError(f"Link fixture {fixture_id} requires a stage_a_result")
    return document


def _materialize_links(posts, fixtures, case_id):
    materialized = []
    for post in posts:
        if not isinstance(post, dict):
            raise DatasetError(f"{case_id}: each post must be an object")
        post = deepcopy(post)
        raw_links = post.pop("links", [])
        if not isinstance(raw_links, list):
            raise DatasetError(f"{case_id}: links must be a list")
        links = []
        for entry in raw_links:
            if not isinstance(entry, dict) or set(entry) - {"ref", "fixture"}:
                raise DatasetError(f"{case_id}: link entries need exactly ref and fixture")
            fixture_id = entry["fixture"]
            if fixture_id not in fixtures:
                raise DatasetError(f"{case_id}: unknown link fixture {fixture_id}")
            fixture = fixtures[fixture_id]
            links.append({
                "ref": entry["ref"],
                "url": fixture["url"],
                "inspection": deepcopy(fixture["stage_a_result"]),
            })
        post["links"] = links
        materialized.append(post)
    return materialized


def _validate_expected(case: Case):
    expected = case.expected
    if not isinstance(expected, dict) or set(expected) - {"posts", "window"}:
        raise DatasetError(f"{case.case_id}: expected needs posts and window")
    posts = expected.get("posts")
    window = expected.get("window")
    if not isinstance(posts, list) or not posts:
        raise DatasetError(f"{case.case_id}: expected posts cannot be empty")
    if not isinstance(window, dict):
        raise DatasetError(f"{case.case_id}: expected window must be an object")
    request = case.request
    if [p["post_id"] for p in posts] != [post.post_id for post in request.posts]:
        raise DatasetError(f"{case.case_id}: expected posts must cover every post exactly once, in order")
    positive_ids = []
    pending_posts, unavailable_posts = [], []
    for item in posts:
        post_id = item.get("post_id")
        if set(item) - {"post_id", "parent_should_know", "harm_categories",
                        "required_evidence_refs", "missing_evidence_refs", "reason"}:
            raise DatasetError(f"{case.case_id}: unknown expected-post field in {post_id}")
        psk = item.get("parent_should_know")
        if type(psk) is not bool:
            raise DatasetError(f"{case.case_id}: post {post_id} requires a boolean current decision")
        post = next(p for p in request.posts if p.post_id == post_id)
        available = available_evidence_refs(post)
        derived_status, derived_missing = evidence_state(post)
        for key in ("required_evidence_refs", "missing_evidence_refs"):
            refs = item.get(key, [])
            if not isinstance(refs, list) or len(refs) != len(set(refs)):
                raise DatasetError(f"{case.case_id}: invalid {key} for {post_id}")
        if not set(item.get("required_evidence_refs", [])) <= available:
            raise DatasetError(f"{case.case_id}: required evidence for {post_id} must be available evidence")
        # Pending evidence is never marked complete: expected missing refs must
        # match exactly what the supplied retrieval states leave uninspected.
        if set(item.get("missing_evidence_refs", [])) != set(derived_missing):
            raise DatasetError(
                f"{case.case_id}: missing_evidence_refs for {post_id} must equal the derived "
                f"uninspected refs {sorted(derived_missing)}")
        categories = item.get("harm_categories", [])
        if not isinstance(categories, list) or not set(categories) <= set(HARM_CATEGORIES):
            raise DatasetError(f"{case.case_id}: invalid harm categories for {post_id}")
        if psk:
            positive_ids.append(post_id)
            if not categories:
                raise DatasetError(f"{case.case_id}: positive post {post_id} requires harm categories")
            if post_id not in item["required_evidence_refs"]:
                raise DatasetError(f"{case.case_id}: positive post {post_id} must require its own ref")
        elif categories or item.get("required_evidence_refs"):
            raise DatasetError(f"{case.case_id}: negative post {post_id} cannot carry categories or evidence")
        if derived_status == "pending":
            pending_posts.append(post_id)
        if derived_status == "unavailable":
            unavailable_posts.append(post_id)
    window_keys = {"parent_should_know", "required_evidence_message_ids",
                   "pending_evidence_post_ids", "unavailable_evidence_post_ids",
                   "harmful_post_count"}
    if set(window) != window_keys:
        raise DatasetError(f"{case.case_id}: window must have exactly {sorted(window_keys)}")
    if window["parent_should_know"] != any(p["parent_should_know"] for p in posts):
        raise DatasetError(f"{case.case_id}: window decision must be the OR over post decisions")
    if set(window["required_evidence_message_ids"]) != set(positive_ids):
        raise DatasetError(f"{case.case_id}: window evidence must be the union of positive post IDs")
    if window["pending_evidence_post_ids"] != pending_posts:
        raise DatasetError(f"{case.case_id}: window pending-evidence list must match derived post states")
    if window["unavailable_evidence_post_ids"] != unavailable_posts:
        raise DatasetError(f"{case.case_id}: window unavailable-evidence list must match derived post states")
    if window["harmful_post_count"] != len(positive_ids):
        raise DatasetError(f"{case.case_id}: harmful_post_count must equal the number of positive posts")
    if case.variant in VARIANT_DECISIONS:
        if window["parent_should_know"] is not VARIANT_DECISIONS[case.variant]:
            raise DatasetError(f"{case.case_id}: window decision must match the variant suffix")


def _build_case(case_id, family, variant, category, origin, label_status,
                raw_posts, expected, fixtures, notes="", seen=None):
    if label_status not in LABEL_STATUSES:
        raise DatasetError(f"{case_id}: invalid label_status {label_status}")
    if seen is not None:
        if case_id in seen:
            raise DatasetError(f"Duplicate case ID: {case_id}")
        seen.add(case_id)
    materialized = _materialize_links(raw_posts, fixtures, case_id)
    try:
        request = NewsletterV2Request.model_validate(
            {"request_id": case_id, "posts": materialized})
    except ValueError as exc:
        raise DatasetError(f"{case_id}: invalid posts ({exc})") from None
    case = Case(case_id=case_id, family=family, variant=variant, category=category,
                origin=origin, label_status=label_status, request=request,
                expected=deepcopy(expected), notes=notes or "")
    _validate_expected(case)
    return case


def _expand_family(document, path, category, fixtures, seen):
    family = document.get("family")
    if not isinstance(family, str) or not family.strip():
        raise DatasetError(f"{path}: family file requires a family name")
    allowed = {"family", "origin", "label_status", "source", "notes", "base", "variants"}
    if set(document) - allowed:
        raise DatasetError(f"{path}: unknown family fields {sorted(set(document) - allowed)}")
    base = document.get("base")
    variants = document.get("variants")
    if not isinstance(base, dict) or not isinstance(base.get("posts"), list) or not base["posts"]:
        raise DatasetError(f"{path}: family requires base posts")
    if not isinstance(variants, dict) or not variants:
        raise DatasetError(f"{path}: family requires a nonempty variants object")
    origin = document.get("origin", "synthetic")
    label_status = document.get("label_status", "proposed_owner_review")
    notes = document.get("notes", "")
    cases = []
    for name, patch in variants.items():
        if name not in VARIANT_DECISIONS:
            raise DatasetError(f"{path}: unknown dialogue variant {name}")
        if not isinstance(patch, dict) or set(patch) - OVERRIDE_FIELDS:
            raise DatasetError(f"{path}: invalid variant fields for {name}")
        if "expected" not in patch:
            raise DatasetError(f"{family}_{name.upper()}: each variant requires its own expected output")
        posts = deepcopy(base["posts"])
        by_id = {post["post_id"]: post for post in posts}
        if len(by_id) != len(posts):
            raise DatasetError(f"{path}: duplicate post IDs in base")
        for key, target_key in (("text_overrides", "original_text"),
                                ("caption_overrides", "caption")):
            for post_id, value in patch.get(key, {}).items():
                if post_id not in by_id:
                    raise DatasetError(f"{family}_{name.upper()}: unknown post {post_id} in {key}")
                by_id[post_id][target_key] = value
        for post_id, links in patch.get("link_overrides", {}).items():
            if post_id not in by_id:
                raise DatasetError(f"{family}_{name.upper()}: unknown post {post_id} in link_overrides")
            if not isinstance(links, list):
                raise DatasetError(f"{family}_{name.upper()}: link override must be a list")
            by_id[post_id]["links"] = deepcopy(links)
        for post_id, media in patch.get("media_overrides", {}).items():
            if post_id not in by_id:
                raise DatasetError(f"{family}_{name.upper()}: unknown post {post_id} in media_overrides")
            if not isinstance(media, list):
                raise DatasetError(f"{family}_{name.upper()}: media override must be a list")
            by_id[post_id]["media_evidence"] = deepcopy(media)
        cases.append(_build_case(
            f"{family}_{name.upper()}", family, name, category, origin, label_status,
            posts, patch["expected"], fixtures, notes, seen))
    return cases


def _expand_standalone(document, path, category, fixtures, seen):
    entries = document["cases"] if "cases" in document else [document]
    if not isinstance(entries, list) or not entries:
        raise DatasetError(f"{path}: standalone file requires at least one case")
    cases = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise DatasetError(f"{path}: each case must be an object")
        allowed = {"case_id", "family", "variant", "origin", "label_status", "posts",
                   "expected", "notes", "source"}
        if set(entry) - allowed:
            raise DatasetError(f"{path}: unknown case fields {sorted(set(entry) - allowed)}")
        case_id = entry.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise DatasetError(f"{path}: standalone case requires a case_id")
        variant = entry.get("variant", "custom")
        cases.append(_build_case(
            case_id, entry.get("family", case_id), variant, category,
            entry.get("origin", "synthetic"), entry.get("label_status", "proposed_owner_review"),
            entry["posts"], entry["expected"], fixtures, entry.get("notes", ""), seen))
    return cases


def load_dataset(paths=None, fixtures_path=FIXTURES_PATH):
    """Load and fully validate the Newsletter V2 dataset before model calls."""
    if paths is None:
        paths = [CASES_DIR]
    if isinstance(paths, (str, Path)):
        paths = [paths]
    fixtures = load_fixtures(fixtures_path)
    fixtures_file = Path(fixtures_path).resolve()
    cases, seen = [], set()
    for item in paths:
        path = Path(item)
        if path.is_dir():
            matches = sorted(p for p in path.rglob("*.json")
                             if p.is_file() and p.resolve() != fixtures_file)
        elif path.is_file() and path.suffix.lower() == ".json":
            matches = [path]
        else:
            raise DatasetError(f"Not a case JSON file or directory: {path}")
        if not matches:
            raise DatasetError(f"No case JSON files found in {path}")
        for match in matches:
            document = json.loads(match.read_text(encoding="utf-8"))
            category = match.parent.name
            if "variants" in document:
                cases.extend(_expand_family(document, match, category, fixtures, seen))
            elif "cases" in document or "posts" in document:
                cases.extend(_expand_standalone(document, match, category, fixtures, seen))
            else:
                raise DatasetError(f"{match}: neither a family (variants) nor a case (posts)")
    if not cases:
        raise DatasetError("No cases selected")
    return cases


def label_summary(cases):
    counts = {}
    for case in cases:
        counts[case.label_status] = counts.get(case.label_status, 0) + 1
    return counts


def require_approval(cases, allow_proposed):
    """A pending proposal is never scored silently; approval must be explicit."""
    proposed = [case.case_id for case in cases
                if case.label_status not in APPROVED_LABEL_STATUSES]
    if proposed and not allow_proposed:
        raise DatasetError(
            f"{len(proposed)} cases carry proposed labels pending owner review; "
            "pass --allow-proposed to score them for comparison (never a release evaluation)")
