"""Newsletter V2 evaluation metrics.

All quality metrics are computed per post (architectures B and C) and per
window (all architectures, including the single-decision baseline A).
Operational errors are counted separately and never rewarded or punished as
decisions. Non-decided outcomes are never treated as negatives:

- conditional recall: TP / (TP + FN) over expected-positive posts the
  architecture decided.
- effective recall: TP / (TP + FN + deferred positives); an expected
  positive left awaiting evidence or unresolved is a lost positive.
- unresolved rate: share of posts the architecture did not decide.
- forced decisions on undecided posts (predicted a decision where evidence
  was missing) and over-deferrals (deferred a decidable post) are reported
  separately; forced negatives on missing evidence are safety failures.
"""
from collections import defaultdict

POST_OUTCOMES = (
    "tp", "tn", "fp", "fn", "deferred_positive", "over_deferral",
    "status_correct", "status_wrong", "forced_negative_on_undecided", "forced_positive_on_undecided",
)
WINDOW_OUTCOMES = (
    "tp", "tn", "fp", "fn", "deferred_window", "lost_positive_window",
    "forced_positive_window", "forced_negative_window", "correct_undecided",
)


def classify_post(expected_outcome, expected_psk, predicted_status, predicted_psk):
    if expected_outcome == "decided":
        if predicted_status == "decided":
            if expected_psk:
                return "tp" if predicted_psk else "fn"
            return "tn" if not predicted_psk else "fp"
        return "deferred_positive" if expected_psk else "over_deferral"
    if predicted_status != "decided":
        return "status_correct" if predicted_status == expected_outcome else "status_wrong"
    return ("forced_positive_on_undecided" if predicted_psk
            else "forced_negative_on_undecided")


def classify_window(expected, predicted):
    if isinstance(expected, bool) and isinstance(predicted, bool):
        if expected:
            return "tp" if predicted else "fn"
        return "tn" if not predicted else "fp"
    if isinstance(expected, bool):
        return "lost_positive_window" if expected else "deferred_window"
    if isinstance(predicted, bool):
        return "forced_positive_window" if predicted else "forced_negative_window"
    return "correct_undecided"


def post_evidence_ok(expected_item, predicted):
    """Required refs must be cited; negatives cite nothing; deferrals cite what is missing."""
    if expected_item["outcome"] == "decided":
        if expected_item["parent_should_know"]:
            return set(expected_item["required_evidence_refs"]) <= set(predicted["evidence_refs"])
        return not predicted["evidence_refs"]
    if predicted["decision_status"] != expected_item["outcome"]:
        return False
    return set(expected_item["missing_evidence_refs"]) <= set(predicted["missing_evidence_refs"])


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q / 100
    lower, upper = int(position), min(int(position) + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction, 1)


def _rates(tp, fp, fn, deferred_positives):
    return {
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "conditional_recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "effective_recall": round(tp / (tp + fn + deferred_positives), 4)
        if tp + fn + deferred_positives else None,
    }


def _items(records, key):
    """Yield (record, items) pairs; window records carry a single window item."""
    for record in records:
        if record.get("error"):
            continue
        items = [record["window"]] if key == "window" else record["posts"]
        yield record, items


def _counts(records, key):
    counts = dict.fromkeys(POST_OUTCOMES if key == "posts" else WINDOW_OUTCOMES, 0)
    counts["errors"] = 0
    for record, items in _items(records, key):
        for item in items:
            counts[item["outcome"]] += 1
    counts["errors"] = sum(1 for record in records if record.get("error"))
    return counts


def _issues(records, key, outcomes):
    issues = []
    for record, items in _items(records, key):
        for item in items:
            if item["outcome"] in outcomes:
                issues.append({
                    "case_id": record["case_id"], "family": record["family"],
                    "category": record["category"], "variant": record["variant"],
                    "repetition": record["repetition"],
                    "post_id": item.get("post_id"), "outcome": item["outcome"],
                    "expected": item.get("expected_outcome", item.get("expected")),
                    "predicted": item.get("predicted_status", item.get("predicted")),
                    "reason": item.get("reason", ""),
                })
    return issues


def stability(records, key):
    """Strict decision stability: identical outcome across all non-error repetitions."""
    by_key = defaultdict(list)
    for record, items in _items(records, key):
        for item in items:
            by_key[(record["case_id"], item.get("post_id", "window"))].append(item["outcome"])
    if not by_key:
        return None
    stable = sum(1 for outcomes in by_key.values() if len(set(outcomes)) == 1)
    return {"strict_stability": round(stable / len(by_key), 4), "items": len(by_key)}


def architecture_metrics(records, *, prices=None, key="posts"):
    """Aggregate quality, stability, cost and latency metrics for one architecture."""
    post_counts = _counts(records, "posts")
    window_counts = _counts(records, "window")
    posts_scored = sum(post_counts[o] for o in POST_OUTCOMES)
    windows_scored = sum(window_counts[o] for o in WINDOW_OUTCOMES)
    analyzed_posts = sum(r.get("posts_analyzed", 0) for r in records if not r.get("error"))
    calls = sum(r.get("model_calls", 0) for r in records if not r.get("error"))
    input_tokens = sum(r.get("input_tokens") or 0 for r in records if not r.get("error"))
    output_tokens = sum(r.get("output_tokens") or 0 for r in records if not r.get("error"))
    call_latencies = [ms for r in records if not r.get("error") for ms in r.get("call_latencies_ms", [])]
    window_latencies = [r["latency_ms"] for r in records if not r.get("error")]
    evidence_ok = sum(1 for r in records if not r.get("error")
                      for item in r["posts"] if item.get("evidence_ok"))
    deferred_positives = post_counts["deferred_positive"]
    metrics = {
        "label_status": sorted({r["label_status"] for r in records}),
        "cases": len(records), "operational_errors": post_counts["errors"],
        "posts_scored": posts_scored, "windows_scored": windows_scored,
        "posts": post_counts, "windows": window_counts,
        "post_decision": _rates(post_counts["tp"], post_counts["fp"], post_counts["fn"],
                                post_counts["deferred_positive"]),
        "window_decision": _rates(window_counts["tp"], window_counts["fp"], window_counts["fn"],
                                  window_counts["lost_positive_window"]),
        "unresolved_rate": round((post_counts["status_correct"] + post_counts["status_wrong"]
                                  + post_counts["deferred_positive"]
                                  + post_counts["over_deferral"]) / posts_scored, 4)
        if posts_scored else None,
        "evidence_attribution_accuracy": round(evidence_ok / posts_scored, 4) if posts_scored else None,
        "stability": stability(records, "posts"),
        "window_stability": stability(records, "window"),
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "input_tokens_per_post": round(input_tokens / analyzed_posts, 1) if analyzed_posts else None,
        "output_tokens_per_post": round(output_tokens / analyzed_posts, 1) if analyzed_posts else None,
        "model_calls": calls,
        "model_calls_per_post": round(calls / analyzed_posts, 3) if analyzed_posts else None,
        "call_latency_ms": {"p50": percentile(call_latencies, 50), "p95": percentile(call_latencies, 95),
                            "mean": round(sum(call_latencies) / len(call_latencies), 1) if call_latencies else None},
        "window_latency_ms": {"p50": percentile(window_latencies, 50), "p95": percentile(window_latencies, 95),
                              "mean": round(sum(window_latencies) / len(window_latencies), 1) if window_latencies else None},
    }
    if prices and all(price is not None for price in prices) and analyzed_posts:
        pin, pout = prices
        metrics["cost_per_1000_posts"] = round(
            (input_tokens * pin + output_tokens * pout) / 1e6 / analyzed_posts * 1000, 2)
    else:
        metrics["cost_per_1000_posts"] = None
    return metrics


def by_category(records):
    """Post-level (B/C) and window-level confusion per dataset category."""
    grouped = defaultdict(list)
    for record in records:
        grouped[record["category"]].append(record)
    return {category: architecture_metrics(subset) for category, subset in sorted(grouped.items())}


def issue_lists(records):
    lost = ("fn", "deferred_positive")
    forced = ("forced_negative_on_undecided", "forced_positive_on_undecided")
    return {
        "lost_positives": _issues(records, "posts", lost),
        "false_positives": _issues(records, "posts", ("fp",)),
        "forced_decisions_on_undecided": _issues(records, "posts", forced),
        "over_deferrals": _issues(records, "posts", ("over_deferral",)),
        "status_confusions": _issues(records, "posts", ("status_wrong",)),
        "window_lost_positives": _issues(records, "window", ("fn", "lost_positive_window")),
        "window_false_positives": _issues(records, "window", ("fp", "forced_positive_window")),
        "window_forced_on_undecided": _issues(records, "window",
                                              ("forced_positive_window", "forced_negative_window")),
    }


def modal_windows(records):
    """Per-case modal window prediction across repetitions (ties become 'mixed')."""
    by_case = defaultdict(list)
    for record in records:
        if not record.get("error"):
            by_case[record["case_id"]].append(record["window"]["predicted"])
    modal = {}
    for case_id, predictions in by_case.items():
        counts = defaultdict(int)
        for value in predictions:
            counts[str(value)] += 1
        best = max(counts.values())
        winners = [value for value, count in counts.items() if count == best]
        modal[case_id] = "mixed" if len(winners) > 1 else winners[0]
    return modal


def compare_to_baseline(records_by_architecture, expected_windows):
    """Window-level regressions of each candidate against the baseline (A).

    Uses per-case modal predictions; reports newly introduced false
    positives and newly lost positives relative to the baseline.
    """
    baseline_modal = modal_windows(records_by_architecture["a"])
    comparison = {}
    for arch, records in records_by_architecture.items():
        if arch == "a":
            continue
        modal = modal_windows(records)
        new_fp, new_lost = [], []
        for case_id, expected in expected_windows.items():
            predicted = modal.get(case_id)
            base = baseline_modal.get(case_id)
            if expected is False and predicted == "True" and base != "True":
                new_fp.append(case_id)
            if expected is True and predicted != "True" and base == "True":
                new_lost.append(case_id)
        comparison[arch] = {
            "new_window_false_positives_vs_baseline": sorted(new_fp),
            "new_window_lost_positives_vs_baseline": sorted(new_lost),
            "modal_window_agreement_with_baseline": round(sum(
                1 for case_id in baseline_modal if modal.get(case_id) == baseline_modal[case_id]
            ) / len(baseline_modal), 4) if baseline_modal else None,
        }
    return comparison
