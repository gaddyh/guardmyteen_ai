"""Paired cache-only Gold/held-out replay of the installed cognitive policy."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import os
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
    def __init__(self, provider, budget):
        self.provider = provider
        self.budget = budget
        self.calls = 0
        self.errors = 0
        self.values = {f: [] for f in FIELDS}

    async def complete_structured(self, **kwargs):
        if self.calls >= self.budget:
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
        return {"calls": self.calls, "errors": self.errors, **{
            field: {"known": sum(v is not None for v in values),
                    "total_known": sum(v for v in values if v is not None)}
            for field, values in self.values.items()
        }}


def summarize(rows):
    summary = {}
    for arm in ARMS:
        stats = Counter()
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


async def run(args, cases, model, key):
    # Same frozen policy used by the existing pseudonymized Gold replay, including
    # its broader offline windows. Runtime/draft sanity is a separate check.
    from experiments.replay_pseudonymized_gold import evaluate_arm
    async with httpx.AsyncClient(timeout=90) as client:
        meters = {
            arm: Meter(OpenAIProvider(client, api_key=key, model=model,
                                     disable_automatic_cache=(arm == "no_write")),
                       args.max_calls)
            for arm in ARMS
        }
        rows = []
        for i, case in enumerate(cases):
            expected = case["expected"]
            required = set(expected.get("required_evidence_ids", expected.get("evidence_message_ids", [])))
            row = {"case_id": case["case_id"], "channel": case["channel"],
                   "expected": expected["parent_should_know"]}
            for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
                result = await evaluate_arm(meters[arm], model, case, case["conversation"])
                row[arm] = {"decision": result["decision"],
                            "required_evidence_hit": required <= set(result.get("evidence_ids", []))}
            rows.append(row)
            print(f"{i+1}/{len(cases)} {row['channel']}: baseline={row['baseline']['decision']} "
                  f"no_write={row['no_write']['decision']}", flush=True)
            if any(m.calls >= m.budget for m in meters.values()):
                break
        return rows, {arm: meter.telemetry() for arm, meter in meters.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("gold", "heldout"), default="gold")
    p.add_argument("--channel", choices=("all", "private", "group"), default="all")
    p.add_argument("--max-calls", type=int, default=2500, help="Per arm")
    p.add_argument("--model", default=os.getenv("OPENAI_MODEL") or os.getenv("GUARD_COGNITIVE_LLM_MODEL", "gpt-6-luna"))
    p.add_argument("--approved-gold", action="store_true", help="Confirm fixtures are approved for provider use")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.max_calls < 1 or (args.dataset == "heldout" and args.channel != "private"):
        p.error("Positive budget required; existing held-out cohort is private only")
    cases, fingerprint = load(args.dataset, args.channel)
    manifest = {"version": COGNITIVE_VERSION, "prompt_hashes": prompt_hashes(),
                "dataset": args.dataset, "channel": args.channel, "case_count": len(cases),
                "dataset_sha256": fingerprint, "model": args.model}
    print(json.dumps(manifest, indent=2))
    if args.dry_run:
        return 0
    key = os.getenv("OPENAI_API_KEY")
    if not key or not args.approved_gold:
        p.error("Set OPENAI_API_KEY and confirm provider-approved fixtures with --approved-gold")
    rows, usage = asyncio.run(run(args, cases, args.model, key))
    summary = summarize(rows)
    complete = len(rows) == len(cases)
    no_write = usage["no_write"]
    writes = no_write["cache_write_tokens"]
    # Unknown telemetry is not proof that writes were suppressed.
    telemetry_pass = writes["known"] == no_write["calls"] and writes["total_known"] == 0
    passed = (complete and telemetry_pass and not any(u["errors"] for u in usage.values())
              and not summary["lost_positive_alerts"] and not summary["new_false_alerts"]
              and not summary["new_evidence_misses"]
              and summary["no_write"]["unresolved"] <= summary["baseline"]["unresolved"]
              and summary["no_write"]["review"] <= summary["baseline"]["review"])
    report = {"manifest": manifest, "complete": complete, "paired_screen_pass": passed,
              "summary": summary, "usage": usage, "rows": rows}
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    root = ROOT / "datasets" / "private"
    root.mkdir(parents=True, exist_ok=True)
    path = root / ("cognitive_no_write_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump(report, f, indent=2)
    print("Paired screen:", "PASS" if passed else "REVIEW", "| Report:", path)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
