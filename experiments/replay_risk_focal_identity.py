"""Replay only Risk with focal dual Identity and frozen Reality/fully isolated input."""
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

from experiments.replay_dual_identity_focal import PROMPT as IDENTITY_PROMPT, valid as valid_identity
from experiments.replay_event_understanding import payload
from experiments.replay_message_mapping import sha
from experiments.replay_situation_risk import DEFS, assess, valid as valid_assessment
from experiments.replay_situation_isolation import value
from guardmyteen_ai.providers.openai import OpenAIProvider

ROOT=Path("datasets/private")


def prepare(identity_source,risk_source,model,identity_rep,risk_rep):
    im=identity_source["manifest"]; rm=risk_source["manifest"]
    if im["model"]!=model or rm["model"]!=model:
        raise ValueError("Model mismatch")
    if im["prompt_sha256"]!=sha(IDENTITY_PROMPT) or rm["assessment_prompt_sha256"]!={k:sha(v[2]) for k,v in DEFS.items()}:
        raise ValueError("Prompt mismatch")
    units=risk_source["fully_isolated_units"]
    id_units={u["id"]:u for u in identity_source["units"]}
    ids={r["id"]:r for r in identity_source["rows"] if r["rep"]==identity_rep}
    baseline={r["id"]:r for r in risk_source["rows"] if r["rep"]==risk_rep}
    if len({u["id"] for u in units})!=len(units) or set(baseline)!={u["id"] for u in units}:
        raise ValueError("Incomplete baseline")
    for u in units:
        uid=u["id"]
        if uid not in id_units or uid not in ids or payload(u)!=payload(id_units[uid]):
            raise ValueError("Identity and Risk input mismatch")
    return units,ids,baseline,sorted(set(id_units)-set(baseline))


async def replay(provider,model,unit,identity,baseline):
    old_reality=baseline["reality"]
    if not identity.get("valid") or not valid_identity(unit,identity["decision"]):
        return {"stage":"risk","valid":False,"skipped":"invalid focal identity"}
    if not old_reality.get("valid") or not valid_assessment(unit,"reality",old_reality["decision"]):
        return {"stage":"risk","valid":False,"skipped":"invalid frozen reality"}
    data={**payload(unit),"identity_assessment":identity["decision"],"reality_assessment":old_reality["decision"]}
    return await assess(provider,model,unit,"risk",data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--identity-source",type=Path,required=True)
    p.add_argument("--risk-source",type=Path,required=True)
    p.add_argument("--identity-rep",type=int,default=1)
    p.add_argument("--risk-rep",type=int,default=1)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args();model=os.getenv("OPENAI_MODEL")
    if not model or min(a.repeats,a.identity_rep,a.risk_rep)<1 or not all(
        path.resolve().is_relative_to(ROOT.resolve()) for path in (a.identity_source,a.risk_source)):
        p.error("Set OPENAI_MODEL, use private sources and positive repeats")
    try:
        si=json.loads(a.identity_source.read_text(encoding="utf-8"))
        sr=json.loads(a.risk_source.read_text(encoding="utf-8"))
        units,ids,baseline,excluded=prepare(si,sr,model,a.identity_rep,a.risk_rep)
    except (ValueError,TypeError,KeyError,OSError) as exc:
        p.error(f"Invalid source: {type(exc).__name__}: {exc}")
    manifest={"model":model,"identity_source":str(a.identity_source),"risk_source":str(a.risk_source),
              "identity_source_sha256":hashlib.sha256(a.identity_source.read_bytes()).hexdigest(),
              "risk_source_sha256":hashlib.sha256(a.risk_source.read_bytes()).hexdigest(),
              "identity_rep":a.identity_rep,"risk_rep":a.risk_rep,"repeats":a.repeats,
              "identity_prompt_sha256":sha(IDENTITY_PROMPT),"risk_prompt":DEFS["risk"][2],
              "risk_prompt_sha256":sha(DEFS["risk"][2]),"reality_prompt_sha256":sha(DEFS["reality"][2]),
              "calls_max":len(units)*a.repeats,"excluded_no_frozen_reality_or_risk":excluded,
              "sole_changed_input":"identity_assessment (dual-role focal identity instead of single-role identity)"}
    print(json.dumps(manifest,indent=2))
    if a.dry_run:return 0
    key=os.getenv("OPENAI_API_KEY")
    if not key:p.error("Set OPENAI_API_KEY locally")
    async def run():
        rows=[]
        async with httpx.AsyncClient(timeout=90) as client:
            provider=OpenAIProvider(client,api_key=key,model=model)
            for rep in range(1,a.repeats+1):
                for u in units:
                    uid=u["id"]
                    r={"id":uid,"rep":rep,"risk":await replay(provider,model,u,ids[uid],baseline[uid])}
                    rows.append(r)
                    print(f"{len(rows)}/{len(units)*a.repeats} {uid} r{rep}: {value(baseline[uid],'risk')} -> {value(r,'risk')}",flush=True)
        return rows
    rows=asyncio.run(run())
    table=Table(title="Risk — frozen full isolation vs focal identity (same Reality and Risk prompt)")
    for h in ("Situation","Conversation role","Event role","Reality","Risk before -> after"):table.add_column(h)
    for u in units:
        uid=u["id"]; identity=ids[uid]; b=baseline[uid]; rr=[r for r in rows if r["id"]==uid]
        d=identity.get("decision",{}) if identity.get("valid") else {}
        table.add_row(uid,",".join(d.get("conversation_role",["unresolved"])),",".join(d.get("event_role",["unresolved"])),
                      value(b,"reality"),value(b,"risk")+" -> "+" / ".join(value(r,"risk") for r in rr))
    Console().print(table)
    for rep in range(1,a.repeats+1):
        rr=[r for r in rows if r["rep"]==rep]
        before=Counter(value(b,"risk") for b in baseline.values()); after=Counter(value(r,"risk") for r in rr)
        compared=[r for r in rr if r["risk"]["valid"] and baseline[r["id"]]["risk"]["valid"]]
        print("rep",rep,"before",dict(before),"after",dict(after),"compared",len(compared),
              "changed",sum(value(r,"risk")!=value(baseline[r["id"]],"risk") for r in compared),
              "unresolved",len(rr)-len(compared))
    focus={"sleepover/S4","bus-outing/S1","direct-threat/S1","image-consent/S1","password-harassment/S1",
           "secrecy-request/S1","birthday-invitation/S1","curly-hair-banter/S1","targeted-exclusion/S2"}
    for u in units:
        uid=u["id"];b=baseline[uid];rr=[r for r in rows if r["id"]==uid]
        if uid not in focus and not any(value(r,"risk")!=value(b,"risk") for r in rr):continue
        print("\n",uid,u["situation"]["description"])
        d=ids[uid].get("decision",{})
        print("  FOCAL IDENTITY",d)
        print("  FROZEN REALITY",b["reality"].get("decision",{}))
        d=b["risk"].get("decision",{})
        print("  BEFORE",value(b,"risk"),d.get("reason",""),d.get("evidence_message_ids",[]))
        for r in rr:
            d=r["risk"].get("decision",{})
            print("  AFTER r",r["rep"],value(r,"risk"),d.get("reason",""),d.get("evidence_message_ids",[]),
                  r["risk"].get("error",r["risk"].get("skipped","")))
    path=ROOT/f"risk_focal_identity_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as f:
        json.dump({"manifest":manifest,"units":units,"focal_identity_rows":[ids[u["id"]] for u in units],
                   "baseline_rows":list(baseline.values()),"rows":rows},f,ensure_ascii=False,indent=2)
    print("Private artifact:",path)
    print("Cached baseline, separate model runs. No risk Gold or accuracy claims. No new Identity/Reality calls or notifications.")
    return 2 if any(not r["risk"]["valid"] for r in rows) else 0

if __name__=="__main__":
    raise SystemExit(main())
