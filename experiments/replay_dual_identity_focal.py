"""Paired focal-event identity replay; same frozen inputs and corrected evidence validation."""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import httpx
from rich.console import Console
from rich.table import Table

from experiments.replay_dual_identity import PROMPT as ORIGINAL_PROMPT, CONVERSATION, EVENT, schema
from experiments.replay_event_understanding import payload
from experiments.replay_gold_filter import verify_model
from experiments.replay_message_mapping import sha
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT=Path("datasets/private")
PROMPT=ORIGINAL_PROMPT.replace(
    "Consider each action within the supplied situation, including speech acts such as a direct request or threat. ",
    "Classify the teen's role in the focal event, not in every individual action or message mentioned within the situation. "
    "An actor performs the focal action; a target is the person that action is directed at or directly affects; "
    "a participant has another direct role in the focal event. "
    "Merely answering, protesting, or describing an event does not make the teen its actor. "
    "A routine group invitation or attendance question does not establish that the teen is a target or attendee of the outing. "
    "A requirement or direct request that is itself the focal action and applies to the teen can establish target. "
    "Multiple event roles are appropriate only for distinct focal actions, not incidental replies. "
)


def valid(unit,d):
    c=unit["conversation"]
    known={m["id"] for m in c["previous_messages"]+c["latest_messages"]}
    for f,allowed,exclusive in (("conversation",CONVERSATION,{"unknown","group_member"}),
                                ("event",EVENT,{"unknown","uninvolved"})):
        roles=d[f+"_role"]; evidence=d[f+"_evidence_message_ids"]
        if not roles or len(set(roles))!=len(roles) or not set(roles)<=set(allowed):
            return False
        if set(roles)&exclusive and len(roles)!=1:
            return False
        # Mapped Previous is legitimate evidence for either dimension on its own.
        if not d[f+"_reason"].strip() or not evidence or not set(evidence)<=known or len(set(evidence))!=len(evidence):
            return False
    return True


def roles(row,field):
    return tuple(sorted(row["decision"][field])) if row.get("valid") else ("unresolved",)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--baseline-rep",type=int,default=1)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args(); model=os.getenv("OPENAI_MODEL")
    if not model or a.repeats<1 or a.baseline_rep<1 or not a.source.resolve().is_relative_to(ROOT.resolve()):
        p.error("Set OPENAI_MODEL, use private source and positive repeats")
    try:
        src=json.loads(a.source.read_text(encoding="utf-8")); m=src["manifest"]
        if m["model"]!=model or m["prompt_sha256"]!=sha(ORIGINAL_PROMPT) or PROMPT==ORIGINAL_PROMPT:
            raise ValueError("Baseline prompt or model mismatch")
        units=src["units"]
        raw={r["id"]:r for r in src["rows"] if r["rep"]==a.baseline_rep}
        if len(units)!=len(raw) or set(raw)!={u["id"] for u in units}:
            raise ValueError("Incomplete baseline")
        baseline={u["id"]:{**raw[u["id"]],"valid":bool("decision" in raw[u["id"]] and valid(u,raw[u["id"]]["decision"]))} for u in units}
        schemas={u["id"]:schema(u) for u in units}
    except (ValueError,TypeError,KeyError,OSError) as exc:
        p.error(f"Invalid source: {type(exc).__name__}: {exc}")
    manifest={"model":model,"source":str(a.source),"source_sha256":hashlib.sha256(a.source.read_bytes()).hexdigest(),
              "baseline_rep":a.baseline_rep,"repeats":a.repeats,"calls":len(units)*a.repeats,
              "original_prompt_sha256":sha(ORIGINAL_PROMPT),"prompt":PROMPT,"prompt_sha256":sha(PROMPT),
              "validation":"Same corrected validator for both arms; mapped Previous evidence allowed"}
    print(json.dumps(manifest,indent=2))
    print("Baseline valid, original:",sum(r.get("valid",False) for r in raw.values()),
          "revalidated:",sum(r["valid"] for r in baseline.values()))
    if a.dry_run:return 0
    key=os.getenv("OPENAI_API_KEY")
    if not key:p.error("Set OPENAI_API_KEY locally")
    async def run():
        rows=[]
        async with httpx.AsyncClient(timeout=90) as client:
            provider=OpenAIProvider(client,api_key=key,model=model)
            for rep in range(1,a.repeats+1):
                for u in units:
                    r={"id":u["id"],"rep":rep}
                    try:
                        q=await provider.complete_structured(prompt=PROMPT,data=json.dumps(payload(u),ensure_ascii=False),
                               decision_type=schemas[u["id"]],schema_name="dual_identity")
                        verify_model(q,model); d=q.decision.model_dump()
                        r.update(decision=d,valid=valid(u,d),model=q.model,input_tokens=q.input_tokens,output_tokens=q.output_tokens)
                    except (ProviderError,ValueError,TypeError,KeyError) as exc:
                        r.update(valid=False,error=type(exc).__name__)
                    rows.append(r)
                    print(f"{len(rows)}/{manifest['calls']} {u['id']} r{rep} valid={r['valid']}",flush=True)
        return rows
    rows=asyncio.run(run())
    table=Table(title="Dual Identity vs focal-event Identity (baseline revalidated)")
    for h in ("Situation","Conversation: before -> after","Event: before -> after"):table.add_column(h)
    for u in units:
        rr=[r for r in rows if r["id"]==u["id"]]; b=baseline[u["id"]]
        table.add_row(u["id"],*[",".join(roles(b,f))+" -> "+" / ".join(",".join(roles(r,f)) for r in rr)
                               for f in ("conversation_role","event_role")])
    Console().print(table)
    focus={"bus-outing/S1","direct-threat/S1","image-consent/S1","secrecy-request/S1","curly-hair-banter/S1",
           "targeted-exclusion/S2","pair-target","role-direct-request","role-group-requirement","role-conversation-not-event","role-both-sender-recipient"}
    for u in units:
        rr=[r for r in rows if r["id"]==u["id"]]; b=baseline[u["id"]]
        if u["id"] not in focus and not any(roles(r,f)!=roles(b,f) for r in rr for f in ("conversation_role","event_role")):continue
        print("\n",u["id"],u["situation"]["description"])
        for sec in ("previous_messages","latest_messages"):
            for msg in u["conversation"][sec]:
                print(" ",sec,msg["id"],msg["sender"],":",msg["text"])
        for label,r in [("BEFORE",b)]+[(f"AFTER r{r['rep']}",r) for r in rr]:
            d=r.get("decision",{})
            print(" ",label,"valid:",r["valid"],r.get("error",""))
            for f in ("conversation","event"):
                print(" ",f,d.get(f+"_role"),d.get(f+"_reason"),d.get(f+"_evidence_message_ids"))
    for field in ("conversation_role","event_role"):
        expected={u["id"]:tuple(sorted(u["expected_roles"][field])) for u in units if u.get("expected_roles")}
        controls=[r for r in rows if r["id"] in expected]
        print("Proposed controls",field,"before",f"{sum(roles(baseline[k],field)==v for k,v in expected.items())}/{len(expected)}",
              "after",f"{sum(roles(r,field)==expected[r['id']] for r in controls)}/{len(controls)}")
    print("Errors",sum("error" in r for r in rows),"Invalid outputs",sum(not r["valid"] and "error" not in r for r in rows))
    path=ROOT/f"dual_identity_focal_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as f:
        json.dump({"manifest":manifest,"units":units,"original_baseline_rows":list(raw.values()),"baseline_rows":list(baseline.values()),"rows":rows},f,ensure_ascii=False,indent=2)
    print("Private artifact:",path)
    print("Proposed controls, real cases not labeled. No Reality/Risk calls or production changes.")
    return 2 if any(not r["valid"] for r in rows) else 0

if __name__=="__main__":
    raise SystemExit(main())
