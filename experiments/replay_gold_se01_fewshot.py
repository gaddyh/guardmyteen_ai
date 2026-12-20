"""Paired U2 Gold regression for isolated prompt variants."""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

import httpx
from rich.console import Console
from rich.table import Table

from experiments import replay_gold_parent_message as gold
from experiments.optimization.dataset import fingerprint
from experiments.replay_parent_message import PROMPTS, notification_route
from experiments.replay_se01_fewshot import BASE, CANDIDATE, EXAMPLE_SUFFIX
from experiments.replay_se01_negative_only import EXPOSURE, EXPOSURE_PROMPT
from guardmyteen_ai.providers.openai import OpenAIProvider

ARMS = (BASE, CANDIDATE)
EXAMPLE_FAMILY = "SE01"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channel", choices=("all", "private", "group"), default="all")
    p.add_argument("--experiment", choices=("fewshot", "exposure"), default="fewshot")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    candidate = CANDIDATE if a.experiment == "fewshot" else EXPOSURE
    arms = (BASE, candidate)
    example_family = EXAMPLE_FAMILY if a.experiment == "fewshot" else None
    model = os.getenv("OPENAI_MODEL")
    if not model:
        p.error("Set OPENAI_MODEL")
    channels = ("private", "group") if a.channel == "all" else (a.channel,)
    items = gold.load_cohorts("gold", channels)
    by_key = {(ch, i.key): i for ch, group in items.items() for i in group}
    gold.PROMPTS = {**PROMPTS, candidate: PROMPTS[BASE] + EXAMPLE_SUFFIX if example_family else EXPOSURE_PROMPT}
    gold.decision_schema = lambda arm: schema_factory(BASE)
    manifest = {
        "model": model, "dataset": "gold", "repeats": 1,
        "arms": {a: hashlib.sha256(gold.PROMPTS[a].encode()).hexdigest() for a in arms},
        "channels": {ch: {"cases": len(group), "sha256": fingerprint(group)}
                     for ch, group in items.items()},
        "example_family": example_family,
        "example_family_cases": sum(i.family == example_family for i in by_key.values()) if example_family else 0,
        "calls": len(by_key) * len(arms),
    }
    print(json.dumps(manifest, indent=2))
    if a.dry_run:
        return 0
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        p.error("Set OPENAI_API_KEY")

    async def run():
        result = []
        async with httpx.AsyncClient(timeout=90) as client:
            provider = OpenAIProvider(client, api_key=key, model=model)
            for arm in arms:
                print("Arm:", arm, flush=True)
                for row in await gold.evaluate(items, None, provider, model, arm):
                    row["arm"] = arm
                    if "actual" in row:
                        d = row["actual"]
                        item = by_key[row["channel"], row["case"]]
                        latest = {m["id"] for m in json.loads(item.conversation)["latest_messages"]}
                        row["evidence_valid"] = row["evidence_valid"] and (
                            not d["parent_should_know"] or bool(latest & set(d["evidence_message_ids"])))
                        row["route"] = notification_route(d)
                        row["output_consistent"] = row["draft_consistent"] and row["route"] != "inconsistent" and (
                            not d["parent_should_know"] or bool(re.search(r"[א-ת]", d["parent_message"] or "")))
                    result.append(row)
        return result

    rows = asyncio.run(run())
    console = Console()
    table = Table(title="Paired Gold — binary labels" + (" (SE01 reported separately)" if example_family else ""))
    for h in ("Cohort", "Arm", "TP", "FN", "FP", "TN", "Errors", "Invalid evidence", "Inconsistent"):
        table.add_column(h)
    scopes = {
        "all except SE01": lambda r: r["family"] != EXAMPLE_FAMILY,
        "private except SE01": lambda r: r["channel"] == "private" and r["family"] != EXAMPLE_FAMILY,
        "group except SE01": lambda r: r["channel"] == "group" and r["family"] != EXAMPLE_FAMILY,
        "SE01 only (in prompt)": lambda r: r["family"] == EXAMPLE_FAMILY,
        "all including SE01": lambda r: True,
    }
    if not example_family:
        scopes = {"all": lambda r: True, **{ch: (lambda r, ch=ch: r["channel"] == ch) for ch in channels}}
    summary = {}
    for name, pred in scopes.items():
        summary[name] = {}
        for arm in arms:
            rr = [r for r in rows if r["arm"] == arm and pred(r)]
            if not rr:
                continue
            s = gold.summarize(rr)["U+message"]
            summary[name][arm] = {**s, "invalid_evidence": sum(r.get("evidence_valid") is False for r in rr),
                                  "inconsistent": sum(r.get("output_consistent") is False for r in rr)}
            c = summary[name][arm]
            table.add_row(name, arm, *(str(c[k]) for k in ("TP","FN","FP","TN","Errors","invalid_evidence","inconsistent")))
    console.print(table)
    paired = {(r["channel"], r["case"], r["arm"]): r for r in rows}
    changes = []
    for (ch, case), item in by_key.items():
        old = paired[ch, case, BASE]
        new = paired[ch, case, candidate]
        if "actual" not in old or "actual" not in new:
            continue
        if old["route"] != new["route"]:
            change = {"channel": ch, "case": case, "family": item.family,
                      "expected_alert": old["expected_alert"], "before": old["route"], "after": new["route"],
                      "before_reason": old["actual"]["reason"], "after_reason": new["actual"]["reason"]}
            changes.append(change)
            print(ch, case, "expected:", old["expected_alert"], old["route"], "->", new["route"])
            print("  U2:", change["before_reason"])
            print("  Candidate:", change["after_reason"])
    print("Route changes are diagnostic; Gold labels are binary, not route ground truth.")
    if example_family:
        print("SE01 variants are in-prompt family; exclude them from generalization claims.")
    path = Path("datasets/private") / f"gold_{a.experiment}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump({"manifest": manifest, "summary": summary, "changes": changes, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("Private artifact:", path)
    return 2 if any("error" in r for r in rows) else 0

from experiments.replay_parent_message import decision_schema as schema_factory

if __name__ == "__main__":
    raise SystemExit(main())
