"""Compare Exposure-threshold candidate against cached U2 on the same 50 group windows."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

import httpx
from rich.console import Console
from rich.table import Table

from experiments.replay_gold_filter import verify_model
from experiments.replay_group_release_screen import ARMS, QUOTAS, ROOT, BASE
from experiments.replay_parent_message import decision_schema, notification_route
from experiments.replay_se01_negative_only import EXPOSURE, EXPOSURE_PROMPT
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def checked_output(actual, snapshot, model):
    latest = {m["id"] for m in snapshot["latest_messages"]}
    allowed = latest | {m["id"] for m in snapshot["previous_messages"]}
    d = decision_schema(BASE).model_validate(actual)
    route = notification_route(actual)
    ev = d.evidence_message_ids
    valid = bool(d.reason.strip()) and len(ev) == len(set(ev)) and set(ev) <= allowed and (
        not d.parent_should_know or bool(set(ev) & latest))
    consistent = route in ("security", "exposure", "no_update") and (
        bool(d.parent_message and re.search(r"[א-ת]", d.parent_message))
        if d.parent_should_know else d.parent_message is None)
    return {"actual": actual, "route": route, "evidence_valid": valid,
            "consistent": consistent, "model": model}


def load_screen(path):
    raw = path.read_bytes()
    screen = json.loads(raw)
    manifest = screen["manifest"]
    model = os.getenv("OPENAI_MODEL") or manifest["model"]
    if not model or manifest["model"] != model:
        raise ValueError("Model mismatch")
    if manifest["arms"] != {k: sha(v) for k, v in ARMS.items()}:
        raise ValueError("Original prompt hash mismatch")
    if manifest["channel"] != "group" or not manifest["input_adapter"].startswith("approximate group split:"):
        raise ValueError("Use the previous/latest group screen, not the older all-latest run")
    cases = screen["cases"]
    rows = screen["results"]
    if (len(cases) != 50 or len(rows) != 50 or
            Counter(c["stratum"] for c in cases) != QUOTAS or
            len({c["id"] for c in cases}) != 50 or len({c["sha256"] for c in cases}) != 50):
        raise ValueError("Unexpected screen sample")
    by_id = {r["id"]: r for r in rows}
    if set(by_id) != {c["id"] for c in cases}:
        raise ValueError("Missing or duplicate cached results")
    cached = {}
    for c in cases:
        snap = json.loads(c["snapshot"])
        if (sha(c["snapshot"]) != c["sha256"] or snap["context"]["chat_type"] != "group"
                or not snap["latest_messages"] or "previous_messages" not in snap):
            raise ValueError("Invalid snapshot")
        row = by_id[c["id"]]
        d = row["arms"][BASE]
        if row["stratum"] != c["stratum"] or "error" in d or not (d["model"] == model or d["model"].startswith(model + "-")):
            raise ValueError("Invalid cached U2 result")
        verified = checked_output(d["actual"], snap, d["model"])
        if not verified["evidence_valid"] or not verified["consistent"] or verified != d:
            raise ValueError("Cached U2 output failed validation")
        cached[c["id"]] = d
    return cases, cached, model, hashlib.sha256(raw).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", type=Path, required=True)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.concurrency < 1 or not a.screen.resolve().is_relative_to(ROOT.resolve()):
        p.error("Use a private screen artifact and positive concurrency")
    try:
        cases, cached, model, source_sha = load_screen(a.screen)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        p.error(f"Invalid screen: {type(exc).__name__}")
    manifest = {"model": model, "screen": str(a.screen), "screen_sha256": source_sha,
                "arms": {BASE: sha(ARMS[BASE]), EXPOSURE: sha(EXPOSURE_PROMPT)},
                "calls": len(cases), "cached_u2_calls": 0,
                "selected": dict(Counter(c["stratum"] for c in cases)),
                "snapshot_hashes": {c["id"]: c["sha256"] for c in cases}}
    print(json.dumps({k: v for k, v in manifest.items() if k != "snapshot_hashes"}, indent=2))
    if a.dry_run:
        return 0
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        p.error("Set OPENAI_API_KEY locally")

    async def run():
        semaphore = asyncio.Semaphore(a.concurrency)
        done = 0
        async with httpx.AsyncClient(timeout=90) as client:
            provider = OpenAIProvider(client, api_key=key, model=model)

            async def one(c):
                nonlocal done
                async with semaphore:
                    try:
                        q = await provider.complete_structured(
                            prompt=EXPOSURE_PROMPT, data=c["snapshot"],
                            decision_type=decision_schema(BASE), schema_name="analysis_decision")
                        verify_model(q, model)
                        if q.model != cached[c["id"]]["model"]:
                            raise ValueError("Effective model differs from cached U2")
                        d = checked_output(q.decision.model_dump(), json.loads(c["snapshot"]), q.model)
                    except (ProviderError, ValueError, KeyError, TypeError) as exc:
                        d = {"error": type(exc).__name__}
                    done += 1
                    print(f"{done}/{len(cases)} candidate windows", flush=True)
                    return {"id": c["id"], "stratum": c["stratum"],
                            "arms": {BASE: cached[c["id"]], EXPOSURE: d}}

            return await asyncio.gather(*(one(c) for c in cases))

    results = asyncio.run(run())
    table = Table(title="Same 50 group windows — cached U2 vs Exposure threshold")
    for name in ("Stratum", "Arm", "Security", "Exposure", "No update", "Errors",
                 "Invalid evidence", "Inconsistent"):
        table.add_column(name)
    for scope in (*QUOTAS, "all"):
        for arm in (BASE, EXPOSURE):
            rr = [r["arms"][arm] for r in results if scope == "all" or r["stratum"] == scope]
            counts = Counter(d.get("route", "error") for d in rr)
            table.add_row(scope, arm, *(str(counts[x]) for x in ("security", "exposure", "no_update", "error")),
                          str(sum(d.get("evidence_valid") is False for d in rr)),
                          str(sum(d.get("consistent") is False for d in rr)))
    Console().print(table)
    transitions = Counter()
    changes = []
    for c, r in zip(cases, results):
        old, new = (r["arms"][k] for k in (BASE, EXPOSURE))
        before, after = old["route"], new.get("route", "error")
        usable = "error" not in new and new["evidence_valid"] and new["consistent"]
        transitions[(before, after if usable else "unresolved")] += 1
        if before != after or not usable:
            changes.append(r)
            print(c["stratum"], c["id"], before, "->", after if usable else "unresolved")
            for arm, d in ((BASE, old), (EXPOSURE, new)):
                if "actual" in d:
                    print(" ", arm, ":", d["actual"]["reason"])
                    print("   draft (UNSENT):", d["actual"]["parent_message"])
                else:
                    print(" ", arm, ":", d.get("error"))
            evidence = set().union(*(set(d.get("actual", {}).get("evidence_message_ids", []))
                                     for d in (old, new)))
            snap = json.loads(c["snapshot"])
            for section in ("previous_messages", "latest_messages"):
                for m in snap[section]:
                    if m["id"] in evidence:
                        print(" ", section, m["id"], m["sender"], ":", m["text"])
    print("Paired transitions (valid and consistent outputs only; otherwise unresolved):")
    for (before, after), n in sorted(transitions.items()):
        print(f"  {before} -> {after}: {n}")
    print("Review changes:", len(changes), "; historical strata are NOT ground truth.")
    path = ROOT / f"group_exposure_candidate_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump({"manifest": manifest, "cases": cases, "results": results, "changes": changes,
                   "transitions": [{"before": b, "after": e, "count": n}
                                   for (b, e), n in sorted(transitions.items())]},
                  f, ensure_ascii=False, indent=2)
    print("Private artifact:", path)
    print("No production writes or notifications. Cached U2; not a simultaneous rerun.")
    return 2 if any(after == "unresolved" for _, after in transitions) else 0


if __name__ == "__main__":
    raise SystemExit(main())
