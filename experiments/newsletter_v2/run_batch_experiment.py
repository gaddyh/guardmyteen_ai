"""Batch-size experiment for architecture B (requirement 6).

Compares batch sizes 1 (quality reference), 10 and 25 on genuinely mixed
batches containing positives, negatives and pending evidence. All dataset
posts are repacked deterministically (same posts, renumbered per batch),
so per-post outcomes are directly comparable across sizes.

Measures per size: effective recall, false positives, evidence attribution,
cross-post contamination (decision flips versus the size-1 reference;
cross-post evidence itself is rejected by the runtime as a contract
violation), operational failure rate, token cost per 1,000 posts and
latency p50/p95. The output recommends a production batch size from
quality, cost and reliability; the owner approves any change.

Usage:
    python -m experiments.newsletter_v2.run_batch_experiment --allow-proposed --repetitions 3
"""
import argparse
import asyncio
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import httpx

from experiments.newsletter_v2 import metrics as M
from experiments.newsletter_v2.batching import batch_composition, flatten_posts, repack
from experiments.newsletter_v2.dataset import ROOT, load_dataset, label_summary, require_approval
from experiments.newsletter_v2.run_eval import TimedProvider, post_record
from guardmyteen_ai.newsletter_v2 import prompts
from guardmyteen_ai.newsletter_v2.runtime import NewsletterV2Engine
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

BATCH_SIZES = (1, 10, 25)


async def run_one_batch(batch, size, rep, client, api_key, model, gate):
    async with gate:
        provider = TimedProvider(OpenAIProvider(client, api_key=api_key, model=model))
        record = {
            "case_id": batch["request"].request_id, "family": "repacked",
            "variant": f"batch-{size}", "category": "repacked",
            "label_status": "proposed_owner_review",
            "architecture": "b", "repetition": rep, "error": None,
            "posts": [], "window": None, "expected_posts": batch["expected"],
            "analyzer_version": None, "model": None, "latency_ms": None,
            "call_latencies_ms": [], "model_calls": 0,
            "input_tokens": None, "output_tokens": None,
            "posts_analyzed": len(batch["expected"]),
            "meta": batch["meta"],
        }
        start = time.monotonic()
        try:
            engine = NewsletterV2Engine(provider, max_posts_per_call=size)
            response = await engine.analyze(batch["request"])
        except ProviderError as exc:
            # Operational failures are counted separately, never as decisions.
            record["error"] = str(exc)[:200]
            record["model"] = ",".join(sorted(set(provider.models))) or None
            record["call_latencies_ms"] = provider.call_latencies_ms
            record["latency_ms"] = int((time.monotonic() - start) * 1000)
            return record
        record.update({
            "analyzer_version": response.analyzer_version, "model": response.model,
            "latency_ms": response.latency_ms, "model_calls": response.model_calls,
            "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
            "call_latencies_ms": provider.call_latencies_ms,
        })
        by_id = {r.post_id: r for r in response.results}
        for expected_item in batch["expected"]:
            record["posts"].append(post_record(expected_item, by_id[expected_item["post_id"]]))
        record["window"] = {"window": "window", "outcome": None, "expected": None, "predicted": None}
        return record


async def run_experiment(cases, repetitions, concurrency, prices, api_key, model):
    items = flatten_posts(cases)
    gate = asyncio.Semaphore(concurrency)
    results = {}
    async with httpx.AsyncClient(timeout=120) as client:
        for size in BATCH_SIZES:
            batches = repack(items, size)
            records = []
            for rep in range(1, repetitions + 1):
                started = time.monotonic()
                rep_records = await asyncio.gather(*(
                    run_one_batch(batch, size, rep, client, api_key, model, gate)
                    for batch in batches))
                records.extend(rep_records)
                errors = sum(1 for r in rep_records if r["error"])
                print(f"batch size {size} rep {rep}: {len(batches)} batches, "
                      f"{errors} operational failures, {time.monotonic() - started:.0f}s", flush=True)
            results[size] = records
    return results


def modal_source_decisions(records):
    """Modal predicted decision per source post across repetitions."""
    by_source = defaultdict(list)
    for record in records:
        if record.get("error"):
            continue
        for item, meta in zip(record["posts"], record["meta"]):
            by_source[(meta["source_case_id"], meta["source_post_id"])].append(item["predicted_psk"])
    modal = {}
    for source, decisions in by_source.items():
        counts = defaultdict(int)
        for value in decisions:
            counts[value] += 1
        best = max(counts.values())
        winners = [value for value, count in counts.items() if count == best]
        modal[source] = "mixed" if len(winners) > 1 else winners[0]
    return modal


def contamination_analysis(results):
    """Decision flips of larger batches versus the size-1 quality reference."""
    reference = modal_source_decisions(results[1])
    analysis = {1: {"flipped_decisions": 0, "flips": []}}
    for size in BATCH_SIZES:
        if size == 1:
            continue
        modal = modal_source_decisions(results[size])
        flips = []
        for source, ref_decision in sorted(reference.items()):
            decision = modal.get(source)
            if decision is not None and decision != "mixed" and ref_decision != "mixed" \
                    and decision != ref_decision:
                flips.append({"source_case": source[0], "source_post": source[1],
                              "size1_decision": ref_decision, f"size{size}_decision": decision})
        analysis[size] = {"flipped_decisions": len(flips), "flips": flips}
    return analysis


def recommend(comparison):
    """Data-driven recommendation; the owner makes the final call.

    A size is acceptable when it matches the size-1 quality reference
    (effective recall within one lost positive, no extra false positives)
    and produced no contract violations; among acceptable sizes the cheapest
    per post wins.
    """
    sizes = {int(size): metrics for size, metrics in comparison["sizes"].items()}
    reference = sizes[1]
    acceptable = set()
    for size, m in sizes.items():
        recall = m["post_decision"]["effective_recall"]
        ref_recall = reference["post_decision"]["effective_recall"]
        if recall is None or ref_recall is None:
            continue
        lost = m["posts"]["fn"] + m["posts"]["deferred_positive"] + m["posts"]["unresolved_positive"]
        ref_lost = (reference["posts"]["fn"] + reference["posts"]["deferred_positive"]
                    + reference["posts"]["unresolved_positive"])
        if m["posts"]["fp"] <= reference["posts"]["fp"] and lost <= ref_lost \
                and m["operational_failures"]["contract"] == 0:
            acceptable.add(size)
    if not acceptable:
        return "No batch size matched the size-1 quality reference; keep size 1 pending review."
    best = min(acceptable, key=lambda s: (
        sizes[s]["input_tokens_per_post"] + sizes[s]["output_tokens_per_post"]))
    return (f"Batch size {best}: matches the size-1 quality reference with no extra false "
            f"positives and no contract violations, at the lowest token cost per post among "
            f"matching sizes ({sizes[best]['input_tokens_per_post']} in / "
            f"{sizes[best]['output_tokens_per_post']} out tokens per post). Final approval "
            f"rests with the owner.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--input-price-per-mtok", type=float,
                        default=float(os.environ.get("GMT_INPUT_PRICE_PER_MTOK", 0) or 0))
    parser.add_argument("--output-price-per-mtok", type=float,
                        default=float(os.environ.get("GMT_OUTPUT_PRICE_PER_MTOK", 0) or 0))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--allow-proposed", action="store_true")
    args = parser.parse_args(argv)

    cases = load_dataset()
    require_approval(cases, args.allow_proposed)
    items = flatten_posts(cases)
    print(f"{len(cases)} cases, {len(items)} posts ({label_summary(cases)})", flush=True)
    for key in ("OPENAI_API_KEY", "OPENAI_MODEL"):
        if not os.environ.get(key, "").strip():
            raise SystemExit(f"{key} is not configured")
    prices = (args.input_price_per_mtok or None, args.output_price_per_mtok or None)
    results = asyncio.run(run_experiment(
        cases, args.repetitions, args.concurrency, prices,
        os.environ["OPENAI_API_KEY"], os.environ["OPENAI_MODEL"]))

    comparison = {"config": {
        "model": os.environ["OPENAI_MODEL"], "repetitions": args.repetitions,
        "shuffle_seed": 42, "prompt_version": prompts.VERSION_SINGLE,
        "input_price_per_mtok": prices[0], "output_price_per_mtok": prices[1],
    }, "sizes": {}}
    for size in BATCH_SIZES:
        batches = repack(items, size)
        metrics = M.architecture_metrics(results[size], prices=prices)
        metrics["batches"] = len(batches)
        metrics["batch_composition"] = batch_composition(batches)
        comparison["sizes"][size] = metrics
    comparison["cross_post_contamination"] = contamination_analysis(results)
    comparison["recommendation"] = recommend(comparison)

    out_dir = args.out or ROOT / "results" / f"batch_experiment_{time.strftime('%Y%m%dT%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Newsletter V2 batch-size experiment (architecture B)", ""]
    lines.append("| metric | " + " | ".join(f"size {s}" for s in BATCH_SIZES) + " |")
    lines.append("|" + "---|" * (len(BATCH_SIZES) + 1))
    rows = [
        ("batches", lambda m: str(m["batches"])),
        ("post TP/TN/FP/FN", lambda m: "/".join(str(m["posts"][k]) for k in ("tp", "tn", "fp", "fn"))),
        ("deferred/unresolved positives", lambda m: (
            f"{m['posts']['deferred_positive']}/{m['posts']['unresolved_positive']}")),
        ("effective recall", lambda m: str(m["post_decision"]["effective_recall"])),
        ("false positives", lambda m: str(m["posts"]["fp"])),
        ("evidence attribution", lambda m: str(m["evidence_attribution_accuracy"])),
        ("operational failures (contract/upstream)", lambda m: (
            f"{m['operational_failures']['total']} ({m['operational_failures']['contract']}/"
            f"{m['operational_failures']['upstream']})")),
        ("input tokens/post", lambda m: str(m["input_tokens_per_post"])),
        ("output tokens/post", lambda m: str(m["output_tokens_per_post"])),
        ("cost per 1,000 posts (USD)", lambda m: str(m["cost_per_1000_posts"])),
        ("call latency p50/p95 ms", lambda m: "/".join(
            str(m["call_latency_ms"][k]) for k in ("p50", "p95"))),
    ]
    for label, extract in rows:
        lines.append(f"| {label} | " + " | ".join(
            str(extract(comparison["sizes"][s])) for s in BATCH_SIZES) + " |")
    lines.append("")
    for size in BATCH_SIZES:
        c = comparison["cross_post_contamination"][size]
        lines.append(f"- size {size}: {c['flipped_decisions']} decisions flipped vs the "
                     f"size-1 reference")
    for size in (10, 25):
        compositions = comparison["sizes"][size]["batch_composition"]
        min_pos = min(c["positives"] for c in compositions)
        min_neg = min(c["negatives"] for c in compositions)
        min_pending = min(c["pending_evidence"] for c in compositions)
        lines.append(f"- size {size} batch mixing (minima): {min_pos} positives, "
                     f"{min_neg} negatives, {min_pending} pending-evidence posts")
    lines += ["", f"**Recommendation:** {comparison['recommendation']}", ""]
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"results written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
