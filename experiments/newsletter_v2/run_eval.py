"""Live Newsletter V2 evaluation CLI (architecture B, approved).

Evaluates the refined single-model analyzer (B, ``newsletter-v2-single-v0.2.0``)
against the dataset with at least three repetitions, and compares it with the
recorded v0.1 baseline run (``--baseline``, default: results/main, arm b)
case by case, highlighting every regression and improvement.

All dataset labels stay as authored: owner-approved production decisions are
reported as such, and scoring proposed labels requires ``--allow-proposed``.
No fixture URL is ever fetched. Run outputs stay local under
``experiments/newsletter_v2/results/`` (gitignored).

Usage:
    python -m experiments.newsletter_v2.run_eval --dry-run
    python -m experiments.newsletter_v2.run_eval --allow-proposed --repetitions 3
    python -m experiments.newsletter_v2.run_eval --allow-proposed --architectures a,b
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
from experiments.newsletter_v2.dataset import (
    ROOT, load_dataset, label_summary, require_approval,
)
from guardmyteen_ai.engine import AnalysisEngine
from guardmyteen_ai.newsletter_v2 import prompts
from guardmyteen_ai.newsletter_v2.adapter import to_legacy_request
from guardmyteen_ai.newsletter_v2.runtime import NewsletterV2Engine
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ARCHITECTURES = ("a", "b")
DEFAULT_BASELINE = ROOT / "results" / "main"
V1_BASELINE_CORRECT = ("tp", "tn", "correct_undecided")
V2_CORRECT = ("tp", "tn")


class TimedProvider:
    """Wraps a provider to record per-call latency and effective model."""

    def __init__(self, inner):
        self.inner = inner
        self.call_latencies_ms = []
        self.models = []

    async def complete(self, *, prompt, data):
        start = time.monotonic()
        result = await self.inner.complete(prompt=prompt, data=data)
        self.call_latencies_ms.append(int((time.monotonic() - start) * 1000))
        self.models.append(result.model)
        return result

    async def complete_structured(self, *, prompt, data, decision_type, schema_name):
        start = time.monotonic()
        result = await self.inner.complete_structured(
            prompt=prompt, data=data, decision_type=decision_type, schema_name=schema_name)
        self.call_latencies_ms.append(int((time.monotonic() - start) * 1000))
        self.models.append(result.model)
        return result


def base_record(case, arch, rep):
    return {
        "case_id": case.case_id, "family": case.family, "variant": case.variant,
        "category": case.category, "label_status": case.label_status,
        "architecture": arch, "repetition": rep, "error": None,
        "posts": [], "window": None, "expected_posts": case.expected["posts"],
        "analyzer_version": None, "model": None, "latency_ms": None,
        "call_latencies_ms": [], "model_calls": 0,
        "input_tokens": None, "output_tokens": None, "posts_analyzed": len(case.request.posts),
    }


def post_record(expected_item, predicted):
    outcome = M.classify_post(expected_item["parent_should_know"],
                              predicted.parent_should_know, predicted.evidence_status)
    return {
        "post_id": predicted.post_id,
        "expected_psk": expected_item["parent_should_know"],
        "expected_categories": expected_item.get("harm_categories", []),
        "expected_required_refs": expected_item.get("required_evidence_refs", []),
        "expected_missing_refs": expected_item.get("missing_evidence_refs", []),
        "predicted_psk": predicted.parent_should_know,
        "predicted_categories": predicted.harm_categories,
        "predicted_severity": predicted.severity,
        "predicted_evidence_refs": predicted.evidence_refs,
        "evidence_status": predicted.evidence_status,
        "missing_evidence_refs": predicted.missing_evidence_refs,
        "retry_recommended": predicted.retry_recommended,
        "outcome": outcome,
        "decision_ok": outcome in ("tp", "tn"),
        "evidence_ok": M.post_evidence_ok(expected_item, predicted.model_dump()),
        "categories_ok": (set(predicted.harm_categories)
                          == set(expected_item.get("harm_categories", []))),
        "reason": predicted.reasoning,
    }


def build_record(case, arch, rep, response, provider):
    record = base_record(case, arch, rep)
    record.update({
        "analyzer_version": response.analyzer_version, "model": response.model,
        "latency_ms": response.latency_ms,
        "model_calls": response.model_calls if arch != "a" else len(provider.call_latencies_ms),
        "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
        "call_latencies_ms": provider.call_latencies_ms or response.call_latencies_ms,
    })
    expected_window = case.expected_window
    if arch == "a":
        decision = response.decision.model_dump()
        predicted = decision["parent_should_know"]
        record["window"] = {
            "window": "window", "outcome": M.classify_window(expected_window["parent_should_know"], predicted),
            "expected": expected_window["parent_should_know"], "predicted": predicted,
            "predicted_evidence_ids": decision["evidence_message_ids"],
            "expected_evidence_ids": expected_window["required_evidence_message_ids"],
            "evidence_ok": (set(decision["evidence_message_ids"])
                            == set(expected_window["required_evidence_message_ids"])),
            "reason": decision["reason"],
        }
        return record
    by_id = {r.post_id: r for r in response.results}
    for expected_item in case.expected["posts"]:
        record["posts"].append(post_record(expected_item, by_id[expected_item["post_id"]]))
    predicted_window = any(r.parent_should_know for r in response.results)
    positive_ids = [r.post_id for r in response.results if r.parent_should_know]
    record["window"] = {
        "window": "window", "outcome": M.classify_window(expected_window["parent_should_know"], predicted_window),
        "expected": expected_window["parent_should_know"], "predicted": predicted_window,
        "predicted_evidence_ids": positive_ids,
        "expected_evidence_ids": expected_window["required_evidence_message_ids"],
        "evidence_ok": set(positive_ids) == set(expected_window["required_evidence_message_ids"]),
        "pending_evidence_post_ids": [r.post_id for r in response.results
                                      if r.evidence_status == "pending"],
        "unavailable_evidence_post_ids": [r.post_id for r in response.results
                                          if r.evidence_status == "unavailable"],
        "retry_recommended_post_ids": [r.post_id for r in response.results if r.retry_recommended],
    }
    return record


async def run_case(case, arch, rep, client, api_key, model, gate):
    async with gate:
        provider = TimedProvider(OpenAIProvider(client, api_key=api_key, model=model))
        record = base_record(case, arch, rep)
        start = time.monotonic()
        try:
            if arch == "a":
                engine = AnalysisEngine(provider)
                response = await engine.analyze(to_legacy_request(case.request))
            else:
                engine = NewsletterV2Engine(provider)
                response = await engine.analyze(case.request)
        except ProviderError as exc:
            # Operational errors are counted separately, never as decisions.
            record["error"] = str(exc)[:200]
            record["model"] = ",".join(sorted(set(provider.models))) or None
            record["call_latencies_ms"] = provider.call_latencies_ms
            record["latency_ms"] = int((time.monotonic() - start) * 1000)
            return record
        return build_record(case, arch, rep, response, provider)


async def run(cases, architectures, repetitions, *, concurrency=8, prices=None):
    for key in ("OPENAI_API_KEY", "OPENAI_MODEL"):
        if not os.environ.get(key, "").strip():
            raise SystemExit(f"{key} is not configured")
    api_key, model = os.environ["OPENAI_API_KEY"], os.environ["OPENAI_MODEL"]
    gate = asyncio.Semaphore(concurrency)
    records_by_architecture = defaultdict(list)
    async with httpx.AsyncClient(timeout=120) as client:
        for rep in range(1, repetitions + 1):
            for arch in architectures:
                started = time.monotonic()
                tasks = [run_case(case, arch, rep, client, api_key, model, gate)
                         for case in cases]
                records = await asyncio.gather(*tasks)
                records_by_architecture[arch].extend(records)
                errors = sum(1 for r in records if r["error"])
                print(f"rep {rep} architecture {arch}: {len(records)} cases, "
                      f"{errors} operational failures, {time.monotonic() - started:.0f}s", flush=True)
    return dict(records_by_architecture)


def load_baseline_run(baseline_dir, arch="b"):
    """Load the recorded v0.1 baseline records for the before/after comparison."""
    runs = baseline_dir / "runs" / arch
    if not runs.is_dir():
        return None
    records = []
    for path in sorted(runs.glob("rep*.json")):
        records.extend(json.loads(path.read_text(encoding="utf-8")))
    return records or None


def write_outputs(out_dir, cases, records_by_architecture, config):
    runs_dir = out_dir / "runs"
    for arch, records in records_by_architecture.items():
        (runs_dir / arch).mkdir(parents=True, exist_ok=True)
        by_rep = defaultdict(list)
        for record in records:
            by_rep[record["repetition"]].append(record)
        for rep, subset in sorted(by_rep.items()):
            (runs_dir / arch / f"rep{rep}.json").write_text(
                json.dumps(subset, ensure_ascii=False, indent=2), encoding="utf-8")
    prices = (config["input_price_per_mtok"], config["output_price_per_mtok"])
    metrics_by_arch = {arch: M.architecture_metrics(records, prices=prices)
                       for arch, records in records_by_architecture.items()}
    comparison = {
        "config": config,
        "label_summary": label_summary(cases),
        "case_count": len(cases),
        "architectures": metrics_by_arch,
        "per_category": {arch: M.by_category(records)
                         for arch, records in records_by_architecture.items()},
        "issues": {arch: M.issue_lists(records)
                   for arch, records in records_by_architecture.items()},
    }
    baseline_records = load_baseline_run(Path(config["baseline"]))
    if baseline_records and "b" in records_by_architecture:
        shared = {c.case_id for c in cases} & {r["case_id"] for r in baseline_records}
        after = records_by_architecture["b"]
        comparison["before_after"] = {
            "baseline": str(config["baseline"]),
            "baseline_version": "newsletter-v2-single-v0.1.0",
            **M.before_after_comparison(baseline_records, after, shared_cases=shared),
            "regression_details": [
                {
                    "case_id": item["case_id"],
                    "reason": next((r["window"].get("reason", "") for r in reversed(after)
                                    if r["case_id"] == item["case_id"] and not r.get("error")), ""),
                }
                for item in M.before_after_comparison(
                    baseline_records, after, shared_cases=shared)["regressions"]
            ],
        }
    (out_dir / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    return comparison


def render_markdown(comparison):
    lines = ["# Newsletter V2 (architecture B, v0.2) evaluation", ""]
    label = ", ".join(f"{k}: {v}" for k, v in comparison["label_summary"].items())
    lines += [f"Cases: {comparison['case_count']} (labels — {label}). Proposed labels are "
              "pending owner review; owner-approved decisions are preserved verbatim.", ""]
    archs = comparison["architectures"]
    lines.append("| metric | " + " | ".join(archs) + " |")
    lines.append("|" + "---|" * (len(archs) + 1))
    rows = [
        ("post TP/TN/FP/FN", lambda m: "/".join(str(m["posts"][k]) for k in ("tp", "tn", "fp", "fn"))),
        ("deferred positives (evidence pending)", lambda m: str(m["posts"]["deferred_positive"])),
        ("unresolved positives (evidence unavailable)", lambda m: str(m["posts"]["unresolved_positive"])),
        ("post precision", lambda m: str(m["post_decision"]["precision"])),
        ("post conditional recall", lambda m: str(m["post_decision"]["conditional_recall"])),
        ("post effective recall (incl. failures)", lambda m: str(m["post_decision"]["effective_recall"])),
        ("pending-evidence posts / decision accuracy", lambda m: (
            f"{m['pending_evidence_posts']} / {m['pending_evidence_decision_accuracy']}")),
        ("evidence attribution", lambda m: str(m["evidence_attribution_accuracy"])),
        ("decision stability", lambda m: str((m["stability"] or {}).get("strict_stability"))),
        ("window TP/TN/FP/FN", lambda m: "/".join(str(m["windows"][k]) for k in ("tp", "tn", "fp", "fn"))),
        ("input tokens/post", lambda m: str(m["input_tokens_per_post"])),
        ("output tokens/post", lambda m: str(m["output_tokens_per_post"])),
        ("model calls/post", lambda m: str(m["model_calls_per_post"])),
        ("cost per 1,000 posts (USD)", lambda m: str(m["cost_per_1000_posts"])),
        ("call latency p50/p95 ms", lambda m: "/".join(
            str(m["call_latency_ms"][k]) for k in ("p50", "p95"))),
        ("operational failures (contract/upstream)", lambda m: (
            f"{m['operational_failures']['total']} "
            f"({m['operational_failures']['contract']}/{m['operational_failures']['upstream']})")),
    ]
    for label_text, extract in rows:
        lines.append(f"| {label_text} | " +
                     " | ".join(str(extract(archs[a])) for a in archs) + " |")
    lines.append("")
    for arch in archs:
        issues = comparison["issues"][arch]
        lost = issues["lost_positives"]
        fps = issues["false_positives"]
        lines += [f"## Architecture {arch.upper()} — every lost positive ({len(lost)}) and "
                  f"false positive ({len(fps)})", ""]
        for item in lost:
            lines.append(f"- LOST {item['case_id']} / {item['post_id']} rep{item['repetition']} "
                         f"[{item['outcome']}] expected={item['expected']} "
                         f"evidence={item['evidence_status']}: {item['reason']}")
        for item in fps:
            lines.append(f"- FP {item['case_id']} / {item['post_id']} rep{item['repetition']}: {item['reason']}")
        lines.append("")
    failures = [(arch, f) for arch in archs for f in comparison["issues"][arch]["operational_failures"]]
    if failures:
        lines += ["## Operational failures", ""]
        for arch, failure in failures:
            lines.append(f"- {arch} rep{failure['repetition']} {failure['case_id']} "
                         f"[{failure['kind']}]: {failure['error']}")
        lines.append("")
    before_after = comparison.get("before_after")
    if before_after:
        lines += ["## Before/after vs v0.1 baseline "
                  f"({before_after['cases_compared']} shared cases, modal correctness)", ""]
        lines.append(f"- regressions: {len(before_after['regressions'])} "
                     f"{[r['case_id'] for r in before_after['regressions']]}")
        lines.append(f"- improvements: {len(before_after['improvements'])} "
                     f"{[i['case_id'] for i in before_after['improvements']]}")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, nargs="*", default=None,
                        help="case JSON files or directories (default: the V2 dataset)")
    parser.add_argument("--architectures", default="b", help="comma-separated subset of a,b")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N cases")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--input-price-per-mtok", type=float,
                        default=float(os.environ.get("GMT_INPUT_PRICE_PER_MTOK", 0) or 0))
    parser.add_argument("--output-price-per-mtok", type=float,
                        default=float(os.environ.get("GMT_OUTPUT_PRICE_PER_MTOK", 0) or 0))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE,
                        help="recorded v0.1 run directory for the before/after comparison")
    parser.add_argument("--allow-proposed", action="store_true",
                        help="score proposed-label cases for comparison; never a release evaluation")
    parser.add_argument("--dry-run", action="store_true",
                        help="load and validate the dataset without any model calls")
    args = parser.parse_args(argv)

    architectures = [a.strip() for a in args.architectures.split(",") if a.strip()]
    if not architectures or any(a not in ARCHITECTURES for a in architectures):
        raise SystemExit(f"--architectures must be a subset of {','.join(ARCHITECTURES)}")
    if args.repetitions < 1 or args.concurrency < 1:
        raise SystemExit("repetitions and concurrency must be positive")
    cases = load_dataset(args.cases)
    if args.limit is not None:
        cases = cases[:args.limit]
    by_family = defaultdict(int)
    for case in cases:
        by_family[case.family] += 1
    print(f"{len(cases)} cases across {len(by_family)} families "
          f"({label_summary(cases)}); categories: "
          + ", ".join(sorted({c.category for c in cases})), flush=True)
    if args.dry_run:
        return 0
    # Scoring proposed labels always requires explicit acknowledgement.
    require_approval(cases, args.allow_proposed)

    config = {
        "model": os.environ.get("OPENAI_MODEL"), "architectures": architectures,
        "repetitions": args.repetitions, "concurrency": args.concurrency,
        "input_price_per_mtok": args.input_price_per_mtok or None,
        "output_price_per_mtok": args.output_price_per_mtok or None,
        "prompt_version": prompts.VERSION_SINGLE,
        "baseline": str(args.baseline),
    }
    records = asyncio.run(run(
        cases, architectures, args.repetitions, concurrency=args.concurrency,
        prices=(config["input_price_per_mtok"], config["output_price_per_mtok"])))
    out_dir = args.out or ROOT / "results" / time.strftime("%Y%m%dT%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison = write_outputs(out_dir, cases, records, config)
    (out_dir / "comparison.md").write_text(render_markdown(comparison), encoding="utf-8")
    print(f"results written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
