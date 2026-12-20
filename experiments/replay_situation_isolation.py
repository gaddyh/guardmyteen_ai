"""Isolate each mapped situation's latest messages; compare with frozen full-context results."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import httpx
from rich.console import Console
from rich.table import Table

from experiments.replay_message_mapping import sha
from experiments.replay_situation_risk import DEFS, evaluate_unit, schema
from guardmyteen_ai.providers.openai import OpenAIProvider

ROOT = Path("datasets/private")


def isolate(unit):
    original = unit["conversation"]
    ids = set(unit["mapped_latest_ids"])
    latest = [m for m in original["latest_messages"] if m["id"] in ids]
    if not latest or {m["id"] for m in latest} != ids:
        raise ValueError("Invalid frozen latest mapping")
    # Keep all metadata, authoritative sender labels, and previous messages unchanged.
    # Previous messages were never mapped, so this is latest-only isolation.
    return {**unit, "conversation": {**original, "latest_messages": latest}}


def value(row, stage):
    item = row[stage]
    return item["value"] if item["valid"] else "unresolved"


def load_baseline(path, model, rep):
    source = json.loads(path.read_text(encoding="utf-8"))
    m = source["manifest"]
    if m["model"] != model or m["prompt_sha256"] != {k: sha(v[2]) for k,v in DEFS.items()}:
        raise ValueError("Baseline model or prompts differ")
    units = source["units"]
    if len({u["id"] for u in units}) != len(units):
        raise ValueError("Duplicate baseline situations")
    baseline = [r for r in source["rows"] if r["rep"] == rep]
    if len(baseline) != len(units) or {r["id"] for r in baseline} != {u["id"] for u in units}:
        raise ValueError("Incomplete baseline repeat")
    return units, {r["id"]: r for r in baseline}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--baseline-rep", type=int, default=1)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    model = os.getenv("OPENAI_MODEL")
    if not model or a.repeats < 1 or a.baseline_rep < 1 or not a.source.resolve().is_relative_to(ROOT.resolve()):
        p.error("Set OPENAI_MODEL, use private source and positive repeats")
    try:
        units, baseline = load_baseline(a.source, model, a.baseline_rep)
        isolated = [isolate(u) for u in units]
        schemas = {u["id"]: {k: schema(u,k).model_json_schema() for k in DEFS} for u in isolated}
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(f"Invalid source: {type(exc).__name__}: {exc}")
    original = {u["id"]: u for u in units}
    removed = {u["id"]: [m["id"] for m in original[u["id"]]["conversation"]["latest_messages"]
                         if m["id"] not in u["mapped_latest_ids"]] for u in isolated}
    manifest = {"model": model, "source": str(a.source),
                "source_sha256": hashlib.sha256(a.source.read_bytes()).hexdigest(),
                "baseline_rep": a.baseline_rep, "repeats": a.repeats,
                "prompts": {k: v[2] for k,v in DEFS.items()}, "prompt_sha256": {k: sha(v[2]) for k,v in DEFS.items()},
                "calls_max": len(units)*a.repeats*3, "removed_latest_ids": removed,
                "changed_inputs": sum(bool(v) for v in removed.values()), "unchanged_inputs": sum(not v for v in removed.values()),
                "previous_policy": "Preserve all previous messages; not mapped in source",
                "schemas": schemas}
    print(json.dumps({k:v for k,v in manifest.items() if k not in {"schemas","removed_latest_ids"}}, indent=2))
    if a.dry_run:
        return 0
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        p.error("Set OPENAI_API_KEY locally")

    async def run():
        rows = []
        async with httpx.AsyncClient(timeout=90) as client:
            provider = OpenAIProvider(client, api_key=key, model=model)
            for rep in range(1, a.repeats+1):
                for u in isolated:
                    result = await evaluate_unit(provider,model,u)
                    row = {"id":u["id"],"rep":rep,**result}
                    rows.append(row)
                    print(f"{len(rows)}/{len(isolated)*a.repeats} {u['id']} r{rep} removed={len(removed[u['id']])}: " +
                          " | ".join(value(baseline[u["id"]],k)+" -> "+value(row,k) for k in DEFS),flush=True)
        return rows

    rows=asyncio.run(run())
    table=Table(title="Full context (cached) vs isolated latest — labels, not accuracy")
    for h in ("Situation","Removed","Identity","Reality","Risk"):
        table.add_column(h)
    for u in isolated:
        uid=u["id"]; rr=[r for r in rows if r["id"]==uid]
        table.add_row(uid,str(len(removed[uid])), *[value(baseline[uid],k)+" -> "+" / ".join(value(r,k) for r in rr) for k in DEFS])
    Console().print(table)
    effects=Table(title="Changes by input cohort (unchanged input = repeat noise control)")
    for h in ("Cohort","Stage","Compared","Changed","Unresolved"):
        effects.add_column(h)
    for changed in (True,False):
        cohort=[r for r in rows if bool(removed[r["id"]])==changed]
        for k in DEFS:
            ok=[r for r in cohort if r[k]["valid"] and baseline[r["id"]][k]["valid"]]
            effects.add_row("isolated" if changed else "unchanged",k,str(len(ok)),
                            str(sum(value(r,k)!=value(baseline[r["id"]],k) for r in ok)),str(len(cohort)-len(ok)))
    Console().print(effects)
    for k in DEFS:
        print(k, "full:",dict(Counter(value(r,k) for r in baseline.values())),
              "isolated:",dict(Counter(value(r,k) for r in rows)))
    for k in ("identity","reality"):
        want={u["id"]:u["expected"][k] for u in units if u.get("expected")}
        print("Proposed control labels",k,"full:",f"{sum(value(baseline[i],k)==v for i,v in want.items())}/{len(want)}",
              "isolated:",f"{sum(value(r,k)==want[r['id']] for r in rows if r['id'] in want)}/{len(want)*a.repeats}")
    # Always show focused identity regressions even if labels did not change.
    focus={"secrecy-request/S1","image-consent/S1","targeted-exclusion/S1","targeted-exclusion/S2",
           "curly-hair-banter/S1","crowded-transit/S1","crowded-transit/S2"}
    for u in isolated:
        uid=u["id"]; rr=[r for r in rows if r["id"]==uid]; old=baseline[uid]
        if uid not in focus and not any(value(r,k)!=value(old,k) for r in rr for k in DEFS):
            continue
        print("\n",uid,u["situation"]["description"],"removed:",removed[uid])
        for m in original[uid]["conversation"]["latest_messages"]:
            print("  KEEP" if m["id"] in u["mapped_latest_ids"] else "  REMOVED",m["id"],m["sender"],":",m["text"])
        for k in DEFS:
            item=old[k]; d=item.get("decision",{})
            print("  FULL",k,value(old,k),d.get("reason",""),d.get("evidence_message_ids",[]))
            for r in rr:
                d=r[k].get("decision",{})
                print("  ISOLATED r",r["rep"],k,value(r,k),d.get("reason",""),d.get("evidence_message_ids",[]))
    path=ROOT / f"situation_isolation_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as f:
        json.dump({"manifest":manifest,"original_units":units,"isolated_units":isolated,"baseline_rows":list(baseline.values()),"rows":rows},f,ensure_ascii=False,indent=2)
    print("Private artifact:",path)
    print("Only latest isolation; previous context unchanged. No new baseline calls. Separate model runs, not proof of improvement.")
    print("Removed messages retained in artifact; not a production suppression policy. No production changes or notifications.")
    return 2 if any(not r[k]["valid"] for r in rows for k in DEFS) else 0


if __name__ == "__main__":
    raise SystemExit(main())
