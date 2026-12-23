"""Newsletter V2 evaluation metrics (v0.2).

Quality is computed per post and per window over the current notification
decision. Evidence availability is derived by the runtime, so it is
reported as a guaranteed property rather than scored model behavior.

- conditional recall: TP / (TP + FN + deferred positives + unresolved
  positives) over successful runs.
- effective recall: the same denominator plus every expected-positive post
  lost to an operational failure; failed cases never leave quality
  denominators in ways that inflate performance.
- deferred positive: an expected-positive post left without an alert while
  its evidence is still pending (recoverable when evidence arrives).
- unresolved positive: an expected-positive post left without an alert while
  its evidence is terminally unavailable.
- operational failures are reported separately and classified as contract
  violations (model output violated the output contract) or upstream errors
  (transport/refusal/timeout); neither is ever a negative decision.
"""
from collections import defaultdict

POST_OUTCOMES = ("tp", "tn", "fp", "fn", "deferred_positive", "unresolved_positive")
WINDOW_OUTCOMES = ("tp", "tn", "fp", "fn")


def classify_post(expected_psk, predicted_psk, evidence_status):
    if predicted_psk and expected_psk:
        return "tp"
    if predicted_psk and not expected_psk:
        return "fp"
    if expected_psk:
        # Expected positive left without an alert: subclass by evidence availability.
        return {"pending": "deferred_positive", "unavailable": "unresolved_positive"}.get(
            evidence_status, "fn")
    return "tn"


def classify_window(expected, predicted):
    if expected:
        return "tp" if predicted else "fn"
    return "fp" if predicted else "tn"


def classify_error(error):
    """Contract violations are model-output failures; the rest is upstream."""
    if not error:
        return None
    return "contract" if error.startswith("Contract violation") else "upstream"


def post_evidence_ok(expected_item, predicted):
    """Required refs must be cited for alerts; no-alert posts cite nothing."""
    if expected_item["parent_should_know"]:
        return set(expected_item["required_evidence_refs"]) <= set(predicted["evidence_refs"])
    return not predicted["evidence_refs"]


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


def _items(records, key):
    """Yield (record, items) pairs; window records carry a single window item.

    Window items without an outcome carry no window semantics (batch-size
    experiment records score per post) and are skipped.
    """
    for record in records:
        if record.get("error"):
            continue
        if key == "window":
            if record["window"].get("outcome") is not None:
                yield record, [record["window"]]
        else:
            yield record, record["posts"]


def _rates(tp, fp, fn, deferred, unresolved, error_positives):
    conditional_denominator = tp + fn + deferred + unresolved
    effective_denominator = conditional_denominator + error_positives
    return {
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "conditional_recall": round(tp / conditional_denominator, 4) if conditional_denominator else None,
        "effective_recall": round(tp / effective_denominator, 4) if effective_denominator else None,
    }


def _counts(records, key):
    counts = dict.fromkeys(POST_OUTCOMES if key == "posts" else WINDOW_OUTCOMES, 0)
    for record, items in _items(records, key):
        for item in items:
            counts[item["outcome"]] += 1
    return counts


def _issues(records, key, outcomes):
    issues = []
    for record, items in _items(records, key):
        for item in items:
            if item["outcome"] in outcomes:
                issues.append({
                    "case_id": record["case_id"], "family": record["family"],
                    "category": record["category"], "variant": record["variant"],
                    "label_status": record["label_status"],
                    "repetition": record["repetition"],
                    "post_id": item.get("post_id"), "outcome": item["outcome"],
                    "expected": item.get("expected_psk", item.get("expected")),
                    "predicted": item.get("predicted_psk", item.get("predicted")),
                    "evidence_status": item.get("evidence_status"),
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


def architecture_metrics(records, *, prices=None):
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
    errors = [r for r in records if r.get("error")]
    error_kinds = defaultdict(int)
    for record in errors:
        error_kinds[classify_error(record["error"])] += 1
    # Expected-positive posts lost to operational failures count against effective recall.
    error_positives = sum(1 for r in errors for item in r.get("expected_posts", [])
                           if item.get("parent_should_know"))
    pending_posts = [item for r in records if not r.get("error")
                     for item in r["posts"] if item.get("evidence_status") != "sufficient"]
    pending_decision_ok = sum(1 for p in pending_posts if p.get("decision_ok"))
    metrics = {
        "label_status": sorted({r["label_status"] for r in records}),
        "cases": len(records),
        "operational_failures": {
            "total": len(errors),
            "contract": error_kinds.get("contract", 0),
            "upstream": error_kinds.get("upstream", 0),
            "expected_positive_posts_lost": error_positives,
        },
        "posts_scored": posts_scored, "windows_scored": windows_scored,
        "posts": post_counts, "windows": window_counts,
        "post_decision": _rates(post_counts["tp"], post_counts["fp"], post_counts["fn"],
                                post_counts["deferred_positive"],
                                post_counts["unresolved_positive"], error_positives),
        "window_decision": _rates(window_counts["tp"], window_counts["fp"], window_counts["fn"],
                                  0, 0, 0),
        "pending_evidence_posts": len(pending_posts),
        "pending_evidence_decision_accuracy": round(pending_decision_ok / len(pending_posts), 4)
        if pending_posts else None,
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
    """Post-level confusion per dataset category."""
    grouped = defaultdict(list)
    for record in records:
        grouped[record["category"]].append(record)
    return {category: architecture_metrics(subset) for category, subset in sorted(grouped.items())}


def issue_lists(records):
    lost = ("fn", "deferred_positive", "unresolved_positive")
    return {
        "lost_positives": _issues(records, "posts", lost),
        "false_positives": _issues(records, "posts", ("fp",)),
        "window_lost_positives": _issues(records, "window", ("fn",)),
        "window_false_positives": _issues(records, "window", ("fp",)),
        "operational_failures": [
            {"case_id": r["case_id"], "repetition": r["repetition"],
             "error": r["error"], "kind": classify_error(r["error"])}
            for r in records if r.get("error")
        ],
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


def modal_case_outcomes(records, correct_outcomes):
    """Per-case modal correctness across repetitions for regression tracking."""
    by_case = defaultdict(list)
    for record in records:
        by_case[record["case_id"]].append(record["window"]["outcome"] in correct_outcomes
                                          if not record.get("error") else None)
    modal = {}
    for case_id, outcomes in by_case.items():
        valid = [o for o in outcomes if o is not None]
        if not valid:
            modal[case_id] = None
        else:
            counts = defaultdict(int)
            for outcome in valid:
                counts[outcome] += 1
            best = max(counts.values())
            winners = [outcome for outcome, count in counts.items() if count == best]
            modal[case_id] = "mixed" if len(winners) > 1 else winners[0]
    return modal


def before_after_comparison(before_records, after_records, *, shared_cases=None):
    """Case-level regressions and improvements of a refined run against a baseline.

    Each arm is judged against the expected labels of its own era; only
    cases present in both runs are compared (modal correctness per case).
    """
    before = modal_case_outcomes(before_records, ("tp", "tn", "correct_undecided"))
    after = modal_case_outcomes(after_records, ("tp", "tn"))
    regressions, improvements = [], []
    for case_id, before_ok in sorted(before.items()):
        if case_id not in after or before_ok is None:
            continue
        if shared_cases is not None and case_id not in shared_cases:
            continue
        after_ok = after[case_id]
        if after_ok is None:
            regressions.append({"case_id": case_id, "before": before_ok, "after": "operational_failure"})
        elif before_ok is True and after_ok is False:
            regressions.append({"case_id": case_id, "before": True, "after": False})
        elif before_ok is False and after_ok is True:
            improvements.append({"case_id": case_id, "before": False, "after": True})
    return {"regressions": regressions, "improvements": improvements,
            "cases_compared": len([c for c in before if c in after and before[c] is not None])}
