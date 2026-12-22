"""Offline paired Gold experiment: original vs message-name pseudonymization.

Uses the expanded approved private/group Gold and the installed frozen
cognitive policy (not U, not production notifications). Live calls require
explicit configuration. All artifacts remain in ignored datasets/private.
"""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile

import httpx

from guardmyteen_ai.pseudonymization import (
    VERSION, DETECTION_PROMPT, DetectionPlan, apply_plan, detect_names, fingerprint,
)

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "datasets" / "private"
# Only for public fictional/approved-deidentified Gold. Never a production key.
GOLD_KEY = b"guardmyteen-offline-gold-v1-not-production"


def load_gold(channels):
    from experiments.optimization.dataset import load_items
    cases = []
    for channel in channels:
        for item in load_items([ROOT/"experiments"/"cases"/channel], channel):
            if type(item.expected["parent_should_know"]) is not bool:
                raise ValueError("Gold requires approved binary labels")
            cases.append({"case_id": f"{channel}/{item.key}", "channel": channel,
                          "family": item.family, "conversation": json.loads(item.conversation),
                          "expected": item.expected})
    if not cases or len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("Missing or duplicate Gold cases")
    return cases


def source_manifest(cases):
    return {"version": VERSION, "source_sha256": fingerprint(cases),
            "detection_prompt_sha256": hashlib.sha256(DETECTION_PROMPT.encode()).hexdigest(),
            "case_count": len(cases),
            "channels": sorted({c["channel"] for c in cases})}


def path_in_private(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ARTIFACTS.resolve()):
        raise ValueError("Artifacts must remain in datasets/private")
    return path


def write_artifact(path, data, *, new=False):
    path = path_in_private(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if new and path.exists():
        raise FileExistsError(path)
    fd, tmp = tempfile.mkstemp(prefix=".pseudo-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
        if new:
            # Atomic exclusive installation, no accidental overwrite.
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def transform(case, plan):
    return apply_plan(case["conversation"], plan, key=GOLD_KEY, scope=case["case_id"])


def validate_prepared(cases, artifact):
    if not artifact.get("complete") or artifact["manifest"]["source"] != source_manifest(cases):
        raise ValueError("Incomplete or different Gold/detection version")
    rows = artifact["rows"]
    if [row["case_id"] for row in rows] != [case["case_id"] for case in cases]:
        raise ValueError("Prepared cases don't match source case order")
    for case, row in zip(cases, rows):
        if row.get("error"):
            raise ValueError("Prepared Gold contains a detection/validation error")
        plan = DetectionPlan.model_validate(row["plan"])
        output, counts = transform(case, plan)
        if row["pseudonymized"] != output or row["counts"] != counts or row["expected"] != case["expected"]:
            raise ValueError("Prepared data no longer reproduces from frozen plan")
    return rows


async def prepare(provider, model, cases, path):
    data = {"manifest": {"source": source_manifest(cases), "detector_model": model},
            "complete": False, "rows": []}
    write_artifact(path, data, new=True)
    for case in cases:
        row = {"case_id": case["case_id"], "expected": case["expected"]}
        try:
            completion = await detect_names(provider, case["conversation"], model=model)
            plan = completion.decision
            output, counts = transform(case, plan)
            row.update(plan=plan.model_dump(), pseudonymized=output, counts=counts,
                       effective_model=completion.model, input_tokens=completion.input_tokens,
                       output_tokens=completion.output_tokens)
        except Exception as exc:
            # Do not echo a provider error that may contain original text.
            row["error"] = type(exc).__name__
        data["rows"].append(row)
        write_artifact(path, data)
        print(f'{len(data["rows"])}/{len(cases)} {case["case_id"]}: '
              f'{row.get("error", row.get("counts"))}', flush=True)
    data["complete"] = not any(row.get("error") for row in data["rows"])
    write_artifact(path, data)
    print("Prepared:", path, "| complete:", data["complete"])
    return 0 if data["complete"] else 2


class BudgetProvider:
    def __init__(self, provider, max_calls):
        self.provider = provider
        self.max_calls = max_calls
        self.calls = Counter()

    async def complete_structured(self, **kwargs):
        from guardmyteen_ai.providers.openai import ProviderError
        if sum(self.calls.values()) >= self.max_calls:
            raise ProviderError("Experiment budget exhausted")
        self.calls[kwargs["schema_name"]] += 1
        return await self.provider.complete_structured(**kwargs)


async def evaluate_arm(provider, model, case, conversation):
    from guardmyteen_ai.cognitive import evaluate, alert_payload
    try:
        # Same frozen policy as replay_cognitive_gold. It accepts the existing
        # expanded 20-message offline sweep, unlike the live API. No draft call.
        # Never supply Gold labels to the analyzer/model.
        row = await evaluate(provider, model, {"case_id": case["case_id"],
                                               "conversation": conversation, "expected": None}, 1)
        decision = row["decision"]
        if row["issues"]:
            return {"decision": "unresolved", "issues": row["issues"]}
        if decision == "alert":
            _, ids, _ = alert_payload(row)
        else:
            ids = []
        return {"decision": decision, "evidence_ids": ids}
    except Exception as exc:
        return {"decision": "unresolved", "error": type(exc).__name__}


def outcome(expected, decision):
    if decision == "alert":
        return "TP" if expected else "FP"
    if decision == "no_alert":
        return "FN" if expected else "TN"
    return decision if decision == "review" else "unresolved"


def summary(rows):
    result = {}
    for channel in sorted({r["channel"] for r in rows}) + ["all"]:
        subset = [r for r in rows if channel == "all" or r["channel"] == channel]
        stats = {}
        for arm in ("original", "pseudonymized"):
            counts = Counter(outcome(r["expected"]["parent_should_know"], r[arm]["decision"]) for r in subset)
            stats[arm] = {k: counts[k] for k in ("TP","TN","FP","FN","review","unresolved")}
            stats[arm]["positive_not_detected"] = sum(
                r["expected"]["parent_should_know"] and r[arm]["decision"] != "alert" for r in subset)
            stats[arm]["required_evidence_hit"] = sum(
                r[arm]["decision"] == "alert" and
                set(r["expected"].get("required_evidence_ids", r["expected"].get("evidence_message_ids", [])))
                    <= set(r[arm].get("evidence_ids", []))
                for r in subset if r["expected"]["parent_should_know"])
        stats["flips"] = sum(r["original"]["decision"] != r["pseudonymized"]["decision"] for r in subset)
        stats["new_FN"] = sum(r["expected"]["parent_should_know"] and r["original"]["decision"] == "alert"
                             and r["pseudonymized"]["decision"] == "no_alert" for r in subset)
        stats["lost_positive_alerts"] = sum(
            r["expected"]["parent_should_know"] and r["original"]["decision"] == "alert"
            and r["pseudonymized"]["decision"] != "alert" for r in subset)
        result[channel] = stats
    return result


async def compare(provider, model, cases, prepared, path, repeats, max_calls):
    from guardmyteen_ai.cognitive import COGNITIVE_VERSION, prompt_hashes
    counted = BudgetProvider(provider, max_calls)
    data = {"manifest": {"source": source_manifest(cases),
                         "prepared_sha256": fingerprint(prepared),
                         "cognitive_version": COGNITIVE_VERSION,
                         "prompt_hashes": prompt_hashes(), "model": model,
                         "repeats": repeats, "max_calls": max_calls},
            "complete": False, "rows": []}
    write_artifact(path, data, new=True)
    for rep in range(1, repeats+1):
        for case, variant in zip(cases, prepared):
            if sum(counted.calls.values()) >= max_calls:
                break
            inputs = {"original": case["conversation"], "pseudonymized": variant["pseudonymized"]}
            order = list(inputs) if rep % 2 else list(reversed(inputs))
            row = {k: case[k] for k in ("case_id", "channel", "family", "expected")}
            row["rep"] = rep
            for arm in order:
                row[arm] = await evaluate_arm(counted, model, case, inputs[arm])
            data["rows"].append(row)
            data["calls_by_stage"] = dict(counted.calls)
            write_artifact(path, data)
            print(f'{rep} {case["case_id"]}: {row["original"]["decision"]} -> '
                  f'{row["pseudonymized"]["decision"]}', flush=True)
        else:
            continue
        break
    data["complete"] = len(data["rows"]) == repeats*len(cases)
    data["summary"] = summary(data["rows"])
    data["per_repeat"] = {str(rep): summary([r for r in data["rows"] if r["rep"] == rep])
                          for rep in range(1,repeats+1)}
    data["changed_cases"] = [{"case_id": r["case_id"], "rep": r["rep"],
                              "expected": r["expected"]["parent_should_know"],
                              "original": r["original"]["decision"],
                              "pseudonymized": r["pseudonymized"]["decision"]}
                             for r in data["rows"] if r["original"]["decision"] != r["pseudonymized"]["decision"]]
    write_artifact(path, data)
    print(json.dumps(data["summary"], ensure_ascii=False, indent=2))
    print("Comparison:", path, "| complete:", data["complete"])
    overall = data["summary"]["all"]
    return 2 if (not data["complete"] or overall["lost_positive_alerts"] or
                 any(overall[arm]["unresolved"] for arm in ("original","pseudonymized"))) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare","compare"))
    parser.add_argument("--channel", choices=("all","private","group"), default="all")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-calls", type=int, default=2500)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--approved-gold", action="store_true",
                        help="Confirm the dataset may be sent to the chosen provider")
    args = parser.parse_args(argv)
    if min(args.repeats,args.max_calls) < 1:
        parser.error("Resource limits must be positive")
    prepared_path = path_in_private(args.prepared)
    channels = ("private","group") if args.channel == "all" else (args.channel,)
    cases = load_gold(channels)
    print(json.dumps(source_manifest(cases), indent=2))
    if args.mode == "compare":
        prepared = validate_prepared(cases, json.loads(prepared_path.read_text(encoding="utf-8")))
        print("Prepared variant counts:", dict(sum((Counter(r["counts"]) for r in prepared), Counter())))
        if not args.report:
            parser.error("--report is required for compare")
        path_in_private(args.report)
    if args.dry_run:
        print("No provider calls. Planned pairs:", len(cases)*args.repeats if args.mode=="compare" else len(cases))
        return 0
    if not args.approved_gold:
        parser.error("Confirm provider-approved Gold using --approved-gold")
    model = os.getenv("PSEUDONYMIZATION_MODEL" if args.mode=="prepare" else "OPENAI_MODEL")
    key = os.getenv("OPENAI_API_KEY")
    if not key or not model:
        parser.error("Configure OPENAI_API_KEY and the selected model locally")
    from guardmyteen_ai.providers.openai import OpenAIProvider
    async def run():
        async with httpx.AsyncClient(timeout=90) as client:
            provider = OpenAIProvider(client, api_key=key, model=model)
            if args.mode == "prepare":
                return await prepare(provider, model, cases, prepared_path)
            return await compare(provider, model, cases, prepared, args.report, args.repeats, args.max_calls)
    return asyncio.run(run())

if __name__ == "__main__":
    raise SystemExit(main())
