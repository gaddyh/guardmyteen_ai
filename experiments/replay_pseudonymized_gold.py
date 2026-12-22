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
    VERSION, DETECTION_PROMPT, REPAIR_PROMPT, DetectionPlan, apply_plan, fingerprint,
)

from guardmyteen_ai.name_pseudonymizer import NamePseudonymizer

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


def validate_row(case, row):
    plan = DetectionPlan.model_validate(row["plan"])
    output, counts = transform(case, plan)
    if row["pseudonymized"] != output or row["counts"] != counts or row["expected"] != case["expected"]:
        raise ValueError("Prepared data no longer reproduces from frozen plan")


def validate_prepared(cases, artifact):
    if not artifact.get("complete") or artifact["manifest"]["source"] != source_manifest(cases):
        raise ValueError("Incomplete or different Gold/detection version")
    rows = artifact["rows"]
    if [row["case_id"] for row in rows] != [case["case_id"] for case in cases]:
        raise ValueError("Prepared cases don't match source case order")
    for case, row in zip(cases, rows):
        if row.get("error"):
            raise ValueError("Prepared Gold contains a detection/validation error")
        validate_row(case, row)
    return rows


def resume_rows(cases, data, model):
    expected_manifest = {"source": source_manifest(cases), "detector_model": model}
    if data["manifest"] != expected_manifest:
        raise ValueError("Resume requires the same Gold, detector prompt/version and model")
    index = {case["case_id"]: i for i, case in enumerate(cases)}
    rows = data["rows"]
    ids = [row["case_id"] for row in rows]
    if (len(set(ids)) != len(ids) or any(cid not in index for cid in ids)
            or ids != sorted(ids, key=index.get)):
        raise ValueError("Checkpoint case IDs do not match source order")
    by_id = {}
    for row in rows:
        case = cases[index[row["case_id"]]]
        if row["expected"] != case["expected"]:
            raise ValueError("Checkpoint expected label differs")
        if not row.get("error"):
            validate_row(case, row)
        by_id[row["case_id"]] = row
    return by_id


async def prepare(provider, model, cases, path, *, resume=False, stop_on_error=False,
                  repair_attempts=2):
    if resume:
        data = json.loads(path.read_text(encoding="utf-8"))
        by_id = resume_rows(cases, data, model)
        print("Resuming: keeping", sum(not r.get("error") for r in by_id.values()),
              "successful rows; retrying failed and missing rows.", flush=True)
    else:
        data = {"manifest": {"source": source_manifest(cases), "detector_model": model},
                "complete": False, "rows": []}
        by_id = {}
        write_artifact(path, data, new=True)

    # This is an exploratory comparison: retain coverage warnings instead of
    # excluding the paired variants. Production callers use strict default.
    pseudonymizer = NamePseudonymizer(provider, model=model, key=GOLD_KEY,
                                     repair_attempts=repair_attempts, strict_coverage=False,
                                     timeout_seconds=300)
    for i, case in enumerate(cases, 1):
        cid = case["case_id"]
        if cid in by_id and not by_id[cid].get("error"):
            continue
        row = {"case_id": cid, "expected": case["expected"]}
        result = await pseudonymizer.pseudonymize(case["conversation"], scope=cid, include_plan=True)
        row["attempts"] = list(result.attempts)
        if result.plan is not None:
            row["plan"] = result.plan.model_dump()
        if result.attempts:
            last = result.attempts[-1]
            row.update(effective_model=last.get("model"), input_tokens=last.get("input_tokens"),
                       output_tokens=last.get("output_tokens"))
        if any(a.get("repair") for a in result.attempts):
            row["repair_prompt_sha256"] = hashlib.sha256(REPAIR_PROMPT.encode()).hexdigest()
        for attempt, metric in enumerate(result.attempts, 1):
            if metric.get("validation_feedback"):
                print(f'{i}/{len(cases)} {cid}: rejected plan {attempt}: {metric["validation_feedback"]}', flush=True)
        if result.status == "unresolved":
            row["error"] = result.failure_code
            if result.validation_error:
                row["validation_error"] = result.validation_error["reason"]
                row["validation_feedback"] = result.validation_error
        else:
            row.update(pseudonymized=result.conversation, counts=result.counts,
                       coverage_candidates=[list(gap) for gap in result.coverage_candidates])
        by_id[cid] = row
        data["rows"] = [by_id[c["case_id"]] for c in cases if c["case_id"] in by_id]
        data["complete"] = False
        write_artifact(path, data)
        print(f'{i}/{len(cases)} {cid}: '
              f'{row.get("validation_error", row.get("error", row.get("counts")))}', flush=True)
        if row.get("error") and stop_on_error:
            break
    data["complete"] = len(by_id) == len(cases) and not any(row.get("error") for row in by_id.values())
    write_artifact(path, data)
    print("Prepared:", path, "| complete:", data["complete"])
    return 0 if data["complete"] else 2


class BudgetProvider:
    def __init__(self, provider, max_calls, max_concurrency=8):
        self.provider = provider
        self.max_calls = max_calls
        self.calls = Counter()
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def complete_structured(self, **kwargs):
        from guardmyteen_ai.providers.openai import ProviderError
        async with self.semaphore:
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


def load_cached_baseline(report, cases, model, policy_hashes, frozen_source):
    """Verify the original frozen Cognitive Gold run, never reuse a U run."""
    manifest = report["manifest"]
    snapshots = {c["case_id"]: hashlib.sha256(json.dumps(
        c["conversation"], ensure_ascii=False).encode()).hexdigest() for c in cases}
    if (not report.get("complete") or manifest.get("dataset") != "gold"
            or manifest.get("model") != model or manifest.get("repeats") != 1
            or manifest.get("frozen_commit") != frozen_source
            or manifest.get("prompt_hashes") != policy_hashes
            or manifest.get("snapshot_hashes") != snapshots):
        raise ValueError("Cached baseline needs complete frozen Cognitive Gold, same model, policy prompts and exact snapshots")
    from guardmyteen_ai.cognitive import alert_payload
    index = {c["case_id"]: c for c in cases}
    baseline = {}
    for row in report["rows"]:
        cid = row["case_id"]
        if cid not in index or cid in baseline:
            raise ValueError("Unexpected or duplicate cached case")
        case = index[cid]
        if (row["expected"] != case["expected"]["parent_should_know"]
                or row["channel"] != case["channel"] or row["family"] != case["family"]):
            raise ValueError("Cached baseline labels or metadata mismatch")
        candidate = row["cognitive"]
        if candidate["issues"]:
            baseline[cid] = {"decision": "unresolved", "issues": candidate["issues"]}
        elif candidate["decision"] == "alert":
            _, ids, _ = alert_payload(candidate)
            baseline[cid] = {"decision": "alert", "evidence_ids": ids}
        elif candidate["decision"] in ("no_alert", "review", "unresolved"):
            baseline[cid] = {"decision": candidate["decision"], "evidence_ids": []}
        else:
            raise ValueError("Invalid cached Cognitive decision")
    if set(baseline) != set(index):
        raise ValueError("Cached baseline misses Gold cases")
    return baseline


def comparison_resume(data, manifest, cases, repeats):
    # Allow increasing the budget after checking all immutable evaluation axes.
    prior = dict(data["manifest"])
    old_limit = prior.pop("max_calls")
    current = dict(manifest)
    new_limit = current.pop("max_calls")
    if prior != current or new_limit < old_limit:
        raise ValueError("Comparison resume requires identical dataset, model, prompts and repeats; budget cannot decrease")
    valid = {(rep,c["case_id"]): c for rep in range(1,repeats+1) for c in cases}
    done = {}
    for row in data["rows"]:
        key = row["rep"],row["case_id"]
        if key not in valid or key in done:
            raise ValueError("Invalid comparison checkpoint keys")
        c = valid[key]
        if any(row[k]!=c[k] for k in ("channel","family","expected")) or any(
                not isinstance(row.get(arm),dict) or "decision" not in row[arm]
                for arm in ("original","pseudonymized")):
            raise ValueError("Comparison checkpoint content differs")
        done[key]=row
    return done


async def compare(provider, model, cases, prepared, path, repeats, max_calls, *,
                  parallel_pairs=4, resume=False, baseline_report=None, reuse_pseudonymized=None):
    from guardmyteen_ai.cognitive import COGNITIVE_VERSION, FROZEN_POLICY_SOURCE, prompt_hashes
    counted = BudgetProvider(provider, max_calls, max_concurrency=parallel_pairs*2)
    manifest = {"source": source_manifest(cases),
                "prepared_sha256": fingerprint(prepared),
                "cognitive_version": COGNITIVE_VERSION,
                "prompt_hashes": prompt_hashes(), "model": model,
                "repeats": repeats, "max_calls": max_calls}
    baseline = None
    if baseline_report is not None:
        if repeats != 1:
            raise ValueError("Cached baseline supports one repeat only")
        baseline = load_cached_baseline(baseline_report, cases, model,
            {k: v for k, v in manifest["prompt_hashes"].items() if k != "parent_draft"},
            FROZEN_POLICY_SOURCE)
        manifest["cached_baseline_sha256"] = fingerprint(baseline_report)
    all_pairs = [(rep,case,variant) for rep in range(1,repeats+1)
                 for case,variant in zip(cases,prepared)]
    if resume:
        data=json.loads(path.read_text(encoding="utf-8"))
        done=comparison_resume(data,manifest,cases,repeats)
        counted.calls.update(data.get("calls_by_stage",{}))
        data["manifest"]=manifest
        print(f"Resuming comparison: {len(done)}/{len(all_pairs)} completed pairs; "
              f"{sum(counted.calls.values())} recorded calls.",flush=True)
    else:
        data={"manifest":manifest,"complete":False,"rows":[]}
        done={}
        if reuse_pseudonymized is not None:
            if baseline is None:
                raise ValueError("Reusing candidate arms requires a verified cached baseline")
            previous_manifest = dict(manifest)
            previous_manifest.pop("cached_baseline_sha256", None)
            reused = comparison_resume(reuse_pseudonymized, previous_manifest, cases, repeats)
            for key, row in reused.items():
                done[key] = {**row, "original": baseline[row["case_id"]]}
            data["rows"] = [done[(rep,c["case_id"])] for rep,c,_ in all_pairs if (rep,c["case_id"]) in done]
            data["reused_prior_comparison_sha256"] = fingerprint(reuse_pseudonymized)
            print(f"Reused {len(done)} previously evaluated pseudonymized arms.", flush=True)
        write_artifact(path,data,new=True)
    pending=[(rep,case,variant) for rep,case,variant in all_pairs
             if (rep,case["case_id"]) not in done]
    data["execution"]={"parallel_pairs":parallel_pairs}

    async def pair(rep,case,variant):
        inputs={"original":case["conversation"],"pseudonymized":variant["pseudonymized"]}
        order=list(inputs) if rep%2 else list(reversed(inputs))
        row={k:case[k] for k in ("case_id","channel","family","expected")}
        row["rep"]=rep
        for arm in order:
            if arm == "original" and baseline is not None:
                row[arm] = baseline[case["case_id"]]
            else:
                row[arm]=await evaluate_arm(counted,model,case,inputs[arm])
        return row

    async def save_completed(row):
        done[(row["rep"],row["case_id"])]=row
        # Keep deterministic report order even when faster pairs finish first.
        data["rows"]=[done[(rep,case["case_id"])] for rep,case,_ in all_pairs
                      if (rep,case["case_id"]) in done]
        data["calls_by_stage"]=dict(counted.calls)
        data["complete"]=False
        write_artifact(path,data)
        print(f'{len(done)}/{len(all_pairs)} rep={row["rep"]} {row["case_id"]}: '
              f'{row["original"]["decision"]} -> {row["pseudonymized"]["decision"]}',flush=True)

    # Bounded chunks; only completed pairs are written. Already accepted
    # checkpoints are preserved on Ctrl-C. In-flight calls can be billed even
    # if their unfinished pair is rerun after interruption.
    for offset in range(0,len(pending),parallel_pairs):
        if sum(counted.calls.values()) >= max_calls:
            break
        chunk=pending[offset:offset+parallel_pairs]
        tasks=[asyncio.create_task(pair(*args)) for args in chunk]
        try:
            for task in asyncio.as_completed(tasks):
                await save_completed(await task)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
    data["complete"]=len(done)==len(all_pairs)
    data["calls_by_stage"]=dict(counted.calls)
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
    parser.add_argument("--resume", action="store_true", help="Resume preparation or comparison checkpoint")
    parser.add_argument("--parallel-pairs", type=int, default=4, help="Concurrent Cognitive A/B pairs (compare only)")
    parser.add_argument("--baseline-report", type=Path, help="Reuse exact frozen Cognitive Gold replay; one repeat only")
    parser.add_argument("--reuse-pseudonymized", type=Path, help="Reuse completed candidate arms in a new cached-baseline report")
    parser.add_argument("--stop-on-error", action="store_true", help="Checkpoint and stop at first prepare failure")
    parser.add_argument("--repair-attempts", type=int, default=2,
                        help="Maximum additional detector calls for locally rejected plans (prepare only)")
    parser.add_argument("--approved-gold", action="store_true",
                        help="Confirm the dataset may be sent to the chosen provider")
    args = parser.parse_args(argv)
    if args.mode == "prepare" and (args.baseline_report or args.reuse_pseudonymized):
        parser.error("Baseline reuse options are comparison-only")
    if args.reuse_pseudonymized and (not args.baseline_report or args.resume):
        parser.error("--reuse-pseudonymized needs --baseline-report and a new report")
    if args.baseline_report and args.repeats != 1:
        parser.error("Cached baseline requires --repeats 1")
    if args.mode != "prepare" and args.stop_on_error:
        parser.error("--stop-on-error is prepare-only")
    if not 1 <= args.parallel_pairs <= 16:
        parser.error("--parallel-pairs must be between 1 and 16")
    if not 0 <= args.repair_attempts <= 3:
        parser.error("--repair-attempts must be between 0 and 3")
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
        baseline_report = None
        reuse_pseudonymized = None
        if args.baseline_report:
            from guardmyteen_ai.cognitive import FROZEN_POLICY_SOURCE, prompt_hashes
            baseline_report = json.loads(path_in_private(args.baseline_report).read_text(encoding="utf-8"))
            baseline_model = os.getenv("OPENAI_MODEL")
            if not baseline_model:
                parser.error("Set OPENAI_MODEL to match the cached baseline")
            load_cached_baseline(baseline_report, cases, baseline_model,
                {k: v for k, v in prompt_hashes().items() if k != "parent_draft"}, FROZEN_POLICY_SOURCE)
            print("Verified cached original Cognitive baseline:", len(cases), "cases")
        if args.reuse_pseudonymized:
            reuse_pseudonymized = json.loads(path_in_private(args.reuse_pseudonymized).read_text(encoding="utf-8"))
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
                return await prepare(provider, model, cases, prepared_path,
                                     resume=args.resume, stop_on_error=args.stop_on_error,
                                     repair_attempts=args.repair_attempts)
            return await compare(provider, model, cases, prepared, args.report, args.repeats, args.max_calls,
                                 parallel_pairs=args.parallel_pairs, resume=args.resume,
                                 baseline_report=baseline_report, reuse_pseudonymized=reuse_pseudonymized)
    return asyncio.run(run())

if __name__ == "__main__":
    raise SystemExit(main())
