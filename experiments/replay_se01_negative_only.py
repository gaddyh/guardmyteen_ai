"""Compare prompt variants on selected recent and historical replay cases."""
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
from experiments.replay_gold_filter import verify_model
from experiments.replay_group_identity import load_cases
from experiments.replay_parent_message import PROMPTS, decision_schema, notification_route
from experiments.replay_se01_fewshot import BASE, CANDIDATE, EXAMPLE_SUFFIX
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

NEGATIVE = "intent-general-he-u2-se01-neg"
# Reuse the exact negative example bytes, first of the pair, with no positive example.
first, second = EXAMPLE_SUFFIX.split("\n\nInput:\n", 1)
negative_output = json.loads(first.split("\nOutput:\n", 1)[1])
positive_output = json.loads(second.split("\nOutput:\n", 1)[1])
assert negative_output["parent_should_know"] is False and positive_output["parent_should_know"] is True
NEGATIVE_SUFFIX = first.replace(
    "Examples of applying the above decision to group conversations (SE01 boundary pair):",
    "Example of applying the above decision to group conversations (SE01 boundary negative):",
    1,
) + "\n"
ARMS = {
    BASE: PROMPTS[BASE],
    CANDIDATE: PROMPTS[BASE] + EXAMPLE_SUFFIX,
    NEGATIVE: PROMPTS[BASE] + NEGATIVE_SUFFIX,
}

EXPOSURE = "intent-general-he-u2-exposure-threshold"
EXPOSURE_PROMPT = PROMPTS[BASE] + "Exposure to inappropriate content does not necessarily warrant notifying the parent.\n"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshots", type=Path, required=True)
    p.add_argument("--screen", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--experiment", choices=("negative-only", "exposure"), default="negative-only")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    arms = ARMS if a.experiment == "negative-only" else {BASE: PROMPTS[BASE], EXPOSURE: EXPOSURE_PROMPT}
    if a.repeats < 1:
        p.error("Use positive repeats")
    model = os.getenv("OPENAI_MODEL")
    if not model:
        p.error("Set OPENAI_MODEL")
    try:
        cases = [{**c, "cohort":"labeled_recent"} for c in load_cases(a.snapshots)]
        screen = json.loads(a.screen.read_text(encoding="utf-8"))
        if screen["manifest"]["model"] != model or screen["manifest"]["arms"] != {
            k:hashlib.sha256(ARMS[k].encode()).hexdigest() for k in (BASE,CANDIDATE)}:
            raise ValueError("Mismatch in model or prior prompts")
        changes = {r["id"] for r in screen["changes"]}
        history = [c for c in screen["cases"] if c["id"] in changes]
        if len(history) != len(changes):
            raise ValueError("Missing historical changes")
        for c in history:
            if hashlib.sha256(c["snapshot"].encode()).hexdigest()!=c["sha256"]:
                raise ValueError("Historical snapshot hash mismatch")
            cases.append({"case_id":c["id"],"snapshot":c["snapshot"],"expected_alert":None,
                          "expected_type":None,"cohort":"unlabeled_changed"})
    except (ValueError,KeyError,TypeError,OSError) as exc:
        p.error(f"Invalid input: {type(exc).__name__}")
    manifest={"model":model,"repeats":a.repeats,"calls":len(cases)*len(arms)*a.repeats,
              "cohorts":dict(Counter(c["cohort"] for c in cases)),
              "arms":{k:hashlib.sha256(v.encode()).hexdigest() for k,v in arms.items()},
              "snapshot_hashes":{c["case_id"]:hashlib.sha256(c["snapshot"].encode()).hexdigest() for c in cases}}
    print(json.dumps(manifest,indent=2))
    if a.dry_run:
        return 0
    key=os.getenv("OPENAI_API_KEY")
    if not key:
        p.error("Set OPENAI_API_KEY")

    async def run():
        rows=[]
        async with httpx.AsyncClient(timeout=90) as client:
            provider=OpenAIProvider(client,api_key=key,model=model)
            for rep in range(a.repeats):
                for i,c in enumerate(cases):
                    snap=json.loads(c["snapshot"])
                    latest={m["id"] for m in snap["latest_messages"]}
                    allowed=latest|{m["id"] for m in snap["previous_messages"]}
                    names=list(arms)
                    offset=(i+rep)%len(names)
                    for arm in names[offset:]+names[:offset]:
                        r={"case_id":c["case_id"],"cohort":c["cohort"],
                           "expected_alert":c["expected_alert"],"expected_type":c["expected_type"],
                           "arm":arm,"rep":rep+1}
                        try:
                            q=await provider.complete_structured(prompt=arms[arm],data=c["snapshot"],
                                        decision_type=decision_schema(BASE),schema_name="analysis_decision")
                            verify_model(q,model)
                            d=q.decision
                            actual=d.model_dump()
                            route=notification_route(actual)
                            ids=d.evidence_message_ids
                            valid=bool(d.reason.strip()) and len(ids)==len(set(ids)) and set(ids)<=allowed and (
                                not d.parent_should_know or bool(set(ids)&latest))
                            consistent=route!="inconsistent" and (
                                bool(d.parent_message and re.search(r"[א-ת]",d.parent_message))
                                if d.parent_should_know else d.parent_message is None)
                            r.update(actual=actual,route=route,evidence_valid=valid,consistent=consistent,model=q.model)
                        except (ProviderError,ValueError,KeyError,TypeError) as exc:
                            r["error"]=type(exc).__name__
                        rows.append(r)
                        print(f"{len(rows)}/{manifest['calls']} {c['case_id']} {arm}: {r.get('route',r.get('error'))}",flush=True)
        return rows

    rows=asyncio.run(run())
    for cohort in ("labeled_recent","unlabeled_changed"):
        for arm in arms:
            rr=[r for r in rows if r["cohort"]==cohort and r["arm"]==arm]
            scores=Counter(r.get("route","error") for r in rr)
            print(cohort,arm,dict(scores),"invalid evidence:",sum(r.get("evidence_valid") is False for r in rr),
                  "inconsistent:",sum(r.get("consistent") is False for r in rr))
            if cohort=="labeled_recent":
                print("  binary matched:",sum("actual" in r and r["actual"]["parent_should_know"]==r["expected_alert"] for r in rr),
                      "route matched:",sum(r.get("route")== (r["expected_type"] or "no_update") for r in rr),"/",len(rr))
    for c in cases:
        for rep in range(1,a.repeats+1):
            rr=[r for r in rows if r["case_id"]==c["case_id"] and r["rep"]==rep]
            if c["cohort"]=="labeled_recent" or len({r.get("route",r.get("error")) for r in rr})>1:
                print(c["case_id"],"rep",rep,"expected:",c["expected_type"] or (
                    "no_update" if c["expected_alert"] is False else "unlabeled"))
                for r in rr:
                    print(" ",r["arm"],r.get("route",r.get("error")))
                    if "actual" in r:
                        print("   reason:",r["actual"]["reason"])
                        print("   draft (UNSENT):",r["actual"]["parent_message"])
    path=Path("datasets/private")/f"{a.experiment}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as f:
        json.dump({"manifest":manifest,"rows":rows},f,ensure_ascii=False,indent=2)
    print("Historical changes are unlabeled. No notifications or production changes.")
    print("Private artifact:",path)
    return 2 if any("error" in r for r in rows) else 0

if __name__=="__main__":
    raise SystemExit(main())
