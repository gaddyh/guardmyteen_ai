"""Paired cache-only Gold/held-out replay of the installed cognitive policy."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import os
import tempfile
from pathlib import Path

import httpx

from guardmyteen_ai.cognitive import COGNITIVE_VERSION, prompt_hashes
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = Path(__file__).resolve().parent.parent
ARMS = ("baseline", "no_write")
FIELDS = ("input_tokens", "output_tokens", "cached_input_tokens", "cache_write_tokens")


def load(dataset, channel):
    from experiments.optimization.dataset import check_heldout, fingerprint, load_items
    channels = ["private", "group"] if channel == "all" else [channel]
    items = []
    for ch in channels:
        gold = load_items([ROOT / "experiments" / "cases" / ch], ch)
        if dataset == "heldout":
            selected = load_items([ROOT / "experiments" / "heldout" / ch], ch)
            check_heldout(gold, selected)
        else:
            selected = gold
        items.extend(selected)
    cases = []
    for item in items:
        if type(item.expected["parent_should_know"]) is not bool:
            raise ValueError("Gold/held-out requires approved binary labels")
        conversation = json.loads(item.conversation)
        cases.append({"case_id": item.key, "channel": conversation["context"]["chat_type"],
                      "conversation": conversation, "expected": item.expected})
    if len({(c["channel"], c["case_id"]) for c in cases}) != len(cases):
        raise ValueError("Duplicate case IDs")
    return cases, fingerprint(items)


class Meter:
    def __init__(self, provider, budget, semaphore=None):
        self.provider = provider
        self.budget = budget
        self.semaphore = semaphore or asyncio.Semaphore(8)
        self.calls = 0
        self.errors = 0
        self.budget_exhausted = False
        self.values = {f: [] for f in FIELDS}

    async def complete_structured(self, **kwargs):
        async with self.semaphore:
            if self.calls >= self.budget:
                self.budget_exhausted = True
                raise ProviderError("Replay call budget exhausted")
            self.calls += 1
            try:
                result = await self.provider.complete_structured(**kwargs)
            except BaseException:
                self.errors += 1
                for values in self.values.values():
                    values.append(None)
                raise
            for field in FIELDS:
                self.values[field].append(getattr(result, field))
            return result

    def telemetry(self):
        return {"calls": self.calls, "errors": self.errors, "budget_exhausted": self.budget_exhausted, **{
            field: {"known": sum(v is not None for v in values),
                    "total_known": sum(v for v in values if v is not None)}
            for field, values in self.values.items()
        }}


def summarize(rows):
    summary = {}
    for arm in ARMS:
        stats = Counter({k: 0 for k in ("TP", "TN", "FP", "FN", "review", "unresolved", "positive_not_detected", "required_evidence_miss")})
        for row in rows:
            result = row[arm]
            decision = result["decision"]
            expected = row["expected"]
            stats["TP" if expected else "FP"] += decision == "alert"
            stats["FN" if expected else "TN"] += decision == "no_alert"
            stats["review" if decision == "review" else "unresolved"] += decision not in ("alert", "no_alert")
            stats["positive_not_detected"] += expected and decision != "alert"
            stats["required_evidence_miss"] += expected and decision == "alert" and not result["required_evidence_hit"]
        summary[arm] = dict(stats)
    summary["lost_positive_alerts"] = sum(
        row["expected"] and row["baseline"]["decision"] == "alert"
        and row["no_write"]["decision"] != "alert" for row in rows)
    summary["new_false_alerts"] = sum(
        not row["expected"] and row["baseline"]["decision"] != "alert"
        and row["no_write"]["decision"] == "alert" for row in rows)
    summary["new_evidence_misses"] = sum(
        row["expected"] and row["baseline"]["decision"] == row["no_write"]["decision"] == "alert"
        and row["baseline"]["required_evidence_hit"] and not row["no_write"]["required_evidence_hit"]
        for row in rows)
    summary["decision_flips"] = sum(row["baseline"]["decision"] != row["no_write"]["decision"] for row in rows)
    return summary


def checkpoint(path, report):
    # Replace atomically after each completed pair; no raw messages/outputs.
    fd, tmp = tempfile.mkstemp(prefix=".cognitive-no-write-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def report_for(manifest, rows, usage, total, *, finished=False):
    rows = sorted(rows, key=lambda r: (r["repeat"], r["index"]))
    summary = summarize(rows)
    complete = finished and len(rows) == total
    writes = usage["no_write"]["cache_write_tokens"]
    telemetry_pass = usage["no_write"]["calls"] > 0 and writes["known"] == usage["no_write"]["calls"] and writes["total_known"] == 0
    passed = (complete and telemetry_pass and not any(u["errors"] or u["budget_exhausted"] for u in usage.values())
              and not summary["lost_positive_alerts"] and not summary["new_false_alerts"]
              and not summary["new_evidence_misses"]
              and summary["no_write"]["unresolved"] <= summary["baseline"]["unresolved"]
              and summary["no_write"]["review"] <= summary["baseline"]["review"])
    # A/A or targeted repeats are diagnostic only, never the full release gate.
    screen = None if manifest["aa_control"] or manifest["selected_indices"] else passed
    return {"manifest": manifest, "complete": complete, "paired_screen_pass": screen,
            "summary": summary, "usage": usage, "rows": rows}


async def run(args, cases, model, key, manifest, path, evaluator=None):
    # Same frozen policy used by the existing pseudonymized Gold replay.
    if evaluator is None:
        from experiments.replay_pseudonymized_gold import evaluate_arm as evaluator
    selected = [(i, c) for i, c in enumerate(cases, 1)
                if not args.case_index or i in args.case_index]
    jobs = [(rep, i, c) for rep in range(1, args.repeats + 1) for i, c in selected]
    total = len(jobs)
    rows = []
    limiter = asyncio.Semaphore(args.max_concurrency)
    pairs = asyncio.Semaphore(args.parallel_pairs)
    second = "control_repeat" if args.aa_control else "no_write"
    async with httpx.AsyncClient(timeout=90) as client:
        meters = {
            arm: Meter(OpenAIProvider(client, api_key=key, model=model,
                                     disable_automatic_cache=(arm == "no_write" and not args.aa_control)),
                       args.max_calls, limiter)
            for arm in ARMS
        }

        def usage():
            return {arm: meter.telemetry() for arm, meter in meters.items()}

        async def pair(rep, i, case):
            async with pairs:
                if any(m.calls >= m.budget for m in meters.values()):
                    return
                expected = case["expected"]
                required = set(expected.get("required_evidence_ids", expected.get("evidence_message_ids", [])))
                row = {"index": i, "repeat": rep, "case_id": case["case_id"],
                       "channel": case["channel"], "expected": expected["parent_should_know"]}
                # Keep both arms sequential within each pair; rotate order by case/repeat.
                for arm in (ARMS if (i + rep) % 2 == 0 else ARMS[::-1]):
                    result = await evaluator(meters[arm], model, case, case["conversation"])
                    row[arm] = {"decision": result["decision"],
                                "required_evidence_hit": required <= set(result.get("evidence_ids", []))}
                rows.append(row)
                left, right = (row[arm]["decision"] for arm in ARMS)
                target = "alert" if row["expected"] else "no_alert"
                mismatch = " MISMATCH" if left != right else ""
                print(f"{len(rows)}/{total} [case {i}, repeat {rep}] "
                      f"{row['channel']}/{row['case_id']} expected={target} "
                      f"baseline={left} {second}={right}{mismatch}", flush=True)
                # Synchronous save: no await between append and checkpoint.
                checkpoint(path, report_for(manifest, rows, usage(), total))

        checkpoint(path, report_for(manifest, rows, usage(), total))
        await asyncio.gather(*(pair(rep, i, case) for rep, i, case in jobs))
        final = report_for(manifest, rows, usage(), total, finished=True)
        checkpoint(path, final)
        return final

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("gold", "heldout"), default="gold")
    p.add_argument("--channel", choices=("all", "private", "group"), default="all")
    p.add_argument("--max-calls", type=int, default=2500, help="Per arm")
    p.add_argument("--model", default=os.getenv("OPENAI_MODEL") or os.getenv("GUARD_COGNITIVE_LLM_MODEL", "gpt-6-luna"))
    p.add_argument("--approved-gold", action="store_true", help="Confirm fixtures are approved for provider use")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--parallel-pairs", type=int, default=4, help="Concurrent case pairs")
    p.add_argument("--max-concurrency", type=int, default=8, help="Global concurrent API calls across both arms")
    p.add_argument("--case-index", type=int, nargs="+", help="1-based case indices; targeted diagnostic")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--aa-control", action="store_true", help="Both arms use baseline; measure ordinary model variance")
    args = p.parse_args()
    if min(args.max_calls, args.parallel_pairs, args.max_concurrency, args.repeats) < 1 or (args.dataset == "heldout" and args.channel != "private"):
        p.error("Positive budget required; existing held-out cohort is private only")
    cases, fingerprint = load(args.dataset, args.channel)
    if args.case_index and (len(set(args.case_index)) != len(args.case_index) or any(i < 1 or i > len(cases) for i in args.case_index)):
        p.error("Case indices must be unique and within the cohort")
    manifest = {"version": COGNITIVE_VERSION, "prompt_hashes": prompt_hashes(),
                "dataset": args.dataset, "channel": args.channel, "case_count": len(cases),
                "dataset_sha256": fingerprint, "model": args.model,
                "parallel_pairs": args.parallel_pairs, "max_concurrency": args.max_concurrency,
                "selected_indices": args.case_index, "repeats": args.repeats,
                "aa_control": args.aa_control,
                "candidate_cache_policy": "baseline (control repeat)" if args.aa_control else "no_write"}
    print(json.dumps(manifest, indent=2))
    if args.dry_run:
        return 0
    key = os.getenv("OPENAI_API_KEY")
    if not key or not args.approved_gold:
        p.error("Set OPENAI_API_KEY and confirm provider-approved fixtures with --approved-gold")
    root = ROOT / "datasets" / "private"
    root.mkdir(parents=True, exist_ok=True)
    path = root / ("cognitive_no_write_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
    print("Checkpoint:", path, flush=True)
    try:
        report = asyncio.run(run(args, cases, args.model, key, manifest, path))
    except KeyboardInterrupt:
        print("Interrupted; completed pairs saved to:", path, flush=True)
        return 130
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    screen = report["paired_screen_pass"]
    print("Paired screen:", "DIAGNOSTIC ONLY" if screen is None else "PASS" if screen else "REVIEW",
          "| Report:", path)
    return 0 if report["complete"] and screen is not False else 2


if __name__ == "__main__":
    raise SystemExit(main())
