"""Offline paired replay of identity prompt variants on private Universal snapshots."""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

import httpx

from experiments.replay_gold_filter import verify_model
from experiments.replay_parent_message import PROMPTS, decision_schema, notification_route
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ARMS = ("intent-general-he", "intent-general-he-u1", "intent-general-he-u2")


def load_cases(path):
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty list of snapshots")
    seen = set()
    for case in cases:
        if case["case_id"] in seen:
            raise ValueError("Duplicate case ID")
        seen.add(case["case_id"])
        snap = json.loads(case["snapshot"])
        if snap["context"]["chat_type"] != "group":
            raise ValueError("Group cases only")
        expected = case["expected_alert"]
        route = case["expected_type"]
        if type(expected) is not bool or (route not in ("security", "exposure") if expected else route is not None):
            raise ValueError("Invalid exploratory label")
        ids = [m["id"] for section in ("previous_messages", "latest_messages") for m in snap[section]]
        if len(set(ids)) != len(ids) or not snap["latest_messages"]:
            raise ValueError("Invalid snapshot IDs or empty latest")
    return cases


async def evaluate(cases, provider, model, repeats):
    rows = []
    for rep in range(repeats):
        order = ARMS[rep % len(ARMS):] + ARMS[:rep % len(ARMS)]
        for case in cases:
            snapshot = case["snapshot"]
            snap = json.loads(snapshot)
            latest = {m["id"] for m in snap["latest_messages"]}
            allowed = latest | {m["id"] for m in snap["previous_messages"]}
            for arm in order:
                row = {"case_id": case["case_id"], "rep": rep + 1,
                       "arm": arm, "expected_alert": case["expected_alert"],
                       "expected_type": case["expected_type"]}
                try:
                    completion = await provider.complete_structured(
                        prompt=PROMPTS[arm], data=snapshot,
                        decision_type=decision_schema(arm), schema_name="analysis_decision")
                    verify_model(completion, model)
                    d = completion.decision
                    actual = d.model_dump()
                    ids = d.evidence_message_ids
                    route = notification_route(actual)
                    consistent = (route != "inconsistent" and
                                  (bool(d.parent_message and d.parent_message.strip() and
                                        re.search(r"[א-ת]", d.parent_message))
                                   if d.parent_should_know else d.parent_message is None))
                    evidence_valid = (bool(d.reason.strip()) and len(ids) == len(set(ids))
                                      and set(ids) <= allowed and
                                      (not d.parent_should_know or bool(set(ids) & latest)))
                    row.update(actual=actual, route=route,
                               decision_match=d.parent_should_know == case["expected_alert"],
                               route_match=route == (case["expected_type"] or "no_update"),
                               evidence_valid=evidence_valid, output_consistent=consistent,
                               model=completion.model)
                except (ProviderError, ValueError, KeyError, TypeError) as exc:
                    row["error"] = type(exc).__name__
                rows.append(row)
                print(f"{row['case_id']} | {arm} | rep={rep+1} | "
                      f"expected={case['expected_type'] or 'no_update'} | "
                      f"actual={row.get('route', row.get('error'))}", flush=True)
                if "actual" in row:
                    print("  reason:", row["actual"]["reason"])
                    print("  draft (UNSENT):", row["actual"]["parent_message"])
                    print("  evidence:", row["actual"]["evidence_message_ids"],
                          "valid:", row["evidence_valid"],
                          "consistent:", row["output_consistent"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    model = os.environ.get("OPENAI_MODEL")
    if not model or args.repeats < 1:
        parser.error("Set OPENAI_MODEL and use positive repeats")
    try:
        cases = load_cases(args.snapshots)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(f"Invalid snapshots: {type(exc).__name__}")
    manifest = {"model": model, "repeats": args.repeats,
                "calls": len(cases) * len(ARMS) * args.repeats,
                "arms": {a: hashlib.sha256(PROMPTS[a].encode()).hexdigest() for a in ARMS},
                "snapshot_hashes": {c["case_id"]: hashlib.sha256(c["snapshot"].encode()).hexdigest()
                                    for c in cases}}
    print(json.dumps(manifest, indent=2))
    if args.dry_run:
        return 0
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        parser.error("Set OPENAI_API_KEY")

    async def run():
        async with httpx.AsyncClient(timeout=90) as client:
            return await evaluate(cases, OpenAIProvider(client, api_key=key, model=model),
                                  model, args.repeats)

    rows = asyncio.run(run())
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        print(arm, "decisions matched:", sum(r.get("decision_match", False) for r in group),
              "/", len(group), "routes matched:", sum(r.get("route_match", False) for r in group),
              "errors:", sum("error" in r for r in group),
              "invalid evidence:", sum(r.get("evidence_valid") is False for r in group),
              "inconsistent output:", sum(r.get("output_consistent") is False for r in group))
    directory = Path("datasets/private")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = directory / f"group_identity_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        json.dump({"manifest": manifest, "rows": rows}, file, ensure_ascii=False, indent=2)
    print("Exploratory labels; no production writes or notifications.")
    print("Private artifact:", path)
    return 2 if any("error" in r for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
