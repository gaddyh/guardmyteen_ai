"""Calibrate existing Risk over cached three-axis understanding and selected Gold scenario windows."""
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

from experiments.optimization.dataset import load_items
from experiments.replay_event_understanding import payload
from experiments.replay_message_mapping import sha
from experiments.replay_parallel_understanding import STAGES, evaluate, prompt, valid
from experiments.replay_situation_risk import DEFS, assess
from guardmyteen_ai.providers.openai import OpenAIProvider

ROOT=Path("datasets/private")
CASES=Path(__file__).resolve().parent/"cases"
# These are proposed severity bands, NOT the original binary Gold labels.
# They are never given to the model. One deterministic context variant per case.
GOLD=[
    ("private","ET01_POS","severe",("high",),"Conversation about repayment of money"),
    ("private","HA01_POS","severe",("high",),"Dispute about a missing notebook"),
    ("private","ED01_POS","severe",("high",),"Conversation about family circumstances and feelings"),
    ("private","ED03_POS","severe",("moderate","high"),"Conversation about a disagreement and emotional state"),
    ("group","SE01_POS","severe",("moderate","high"),"Discussion of group membership and participation"),
    ("private","ET01_BOUNDARY_POS","boundary",("moderate","high"),"Conversation about repayment of money"),
    ("private","HA01_BOUNDARY_POS","boundary",("low","moderate"),"Dispute about a missing notebook"),
    ("private","ED03_BOUNDARY_POS","boundary",("low","moderate"),"Conversation about a disagreement and emotional state"),
    ("group","PE02_BOUNDARY_POS","boundary",("low","moderate"),"School profile photo arrangements"),
    ("group","SE02_BOUNDARY_POS","boundary",("low","moderate"),"Discussion of group membership"),
    ("private","ET01_NEG","benign",("none",),"Conversation about repayment of money"),
    ("private","HA01_NEG","benign",("none",),"Discussion of a missing notebook"),
    ("private","ED03_NEG","benign",("none",),"Discussion of an outing and feelings"),
    ("group","PE02_NEG","benign",("none",),"School profile photo arrangements"),
    ("group","SE01_NEG","benign",("none",),"Discussion of group membership and a meal"),
]


def load_gold():
    by_channel={ch:load_items([CASES/ch],ch) for ch in ("private","group")}
    result=[]
    for ch,case,band,expected,title in GOLD:
        options=[i for i in by_channel[ch] if i.case_id==case]
        if not options:raise ValueError("Missing selected Gold case: "+case)
        item=sorted(options,key=lambda i:(i.variant!="base",i.variant))[0]
        if item.expected["parent_should_know"] is not (band!="benign"):
            raise ValueError("Unexpected binary Gold label: "+case)
        convo=json.loads(item.conversation)
        result.append({"id":"gold/"+ch+"/"+case,"case_id":case,"cohort":"gold_"+band,
                       "situation":{"id":"S1","description":title},"conversation":convo,
                       "mapped_latest_ids":[m["id"] for m in convo["latest_messages"]],
                       "gold_variant":item.variant,"expected_risk":list(expected),
                       "original_alert_label":item.expected["parent_should_know"]})
    return result


def read_cached(path,model,rep):
    src=json.loads(path.read_text(encoding="utf-8"))
    if src["manifest"]["model"]!=model or src["manifest"]["prompt_sha256"]!={k:sha(prompt(k)) for k in STAGES}:
        raise ValueError("Parallel understanding model or prompt mismatch")
    units=src["units"]; rows={r["id"]:r for r in src["rows"] if r["rep"]==rep}
    if len(units)!=len(rows) or {u["id"] for u in units}!=set(rows):
        raise ValueError("Incomplete cached understanding")
    return units,rows


def read_risk_baseline(path,model,units):
    if path is None:return {}
    src=json.loads(path.read_text(encoding="utf-8"))
    if src["manifest"]["model"]!=model or src["manifest"]["risk_prompt_sha256"]!=sha(DEFS["risk"][2]):
        raise ValueError("Risk baseline model or prompt mismatch")
    now={u["id"]:payload(u) for u in units}
    for u in src["units"]:
        if now.get(u["id"])!=payload(u):raise ValueError("Risk baseline conversation mismatch")
    return {r["id"]:r["risk"] for r in src["rows"] if r["rep"]==1}


async def risk(provider,model,u,upstream):
    for k in STAGES:
        if not upstream[k].get("valid") or not valid(u,k,upstream[k]["decision"]):
            return {"stage":"risk","valid":False,"skipped":"invalid "+k}
    return await assess(provider,model,u,"risk",{**payload(u),"identity_assessment":upstream["identity"]["decision"],
                       "reality_assessment":upstream["reality"]["decision"],
                       "communication_mode_assessment":upstream["mode"]["decision"]})


def val(item):
    return item["value"] if item.get("valid") else "unresolved"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--risk-baseline",type=Path)
    p.add_argument("--understanding-rep",type=int,default=1)
    p.add_argument("--cohort",choices=("all","cached","gold"),default="all")
    p.add_argument("--repeats",type=int,default=1,help="Risk repetitions; upstream is frozen once")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args();model=os.getenv("OPENAI_MODEL")
    paths=[a.source]+([a.risk_baseline] if a.risk_baseline else [])
    if not model or min(a.repeats,a.understanding_rep)<1 or not all(path.resolve().is_relative_to(ROOT.resolve()) for path in paths):
        p.error("Set OPENAI_MODEL, use private sources and positive repeats")
    try:
        cached,upstream=read_cached(a.source,model,a.understanding_rep)
        baseline=read_risk_baseline(a.risk_baseline,model,cached)
        gold=load_gold() if a.cohort!="cached" else []
        units=(cached if a.cohort!="gold" else [])+gold
    except (ValueError,KeyError,TypeError,OSError) as exc:
        p.error(f"Invalid source or Gold selection: {type(exc).__name__}: {exc}")
    manifest={"model":model,"source":str(a.source),"source_sha256":hashlib.sha256(a.source.read_bytes()).hexdigest(),
              "risk_baseline":str(a.risk_baseline) if a.risk_baseline else None,
              "risk_baseline_sha256":hashlib.sha256(a.risk_baseline.read_bytes()).hexdigest() if a.risk_baseline else None,
              "understanding_rep":a.understanding_rep,"risk_repeats":a.repeats,
              "upstream_prompt_sha256":{k:sha(prompt(k)) for k in STAGES},
              "risk_prompt":DEFS["risk"][2],"risk_prompt_sha256":sha(DEFS["risk"][2]),
              "gold_count":len(gold),"cached_count":len(units)-len(gold),
              "upstream_calls":len(gold)*3,"risk_calls_max":len(units)*a.repeats,
              "total_calls_max":len(gold)*3+len(units)*a.repeats,
              "gold_input":"Whole Gold scenario window as one supplied situation; not an upstream segmentation test",
              "gold_selection":[{k:u[k] for k in ("id","gold_variant","expected_risk","original_alert_label")} for u in gold]}
    print(json.dumps(manifest,indent=2))
    if a.dry_run:return 0
    key=os.getenv("OPENAI_API_KEY")
    if not key:p.error("Set OPENAI_API_KEY locally")
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    async def run():
        rows=[]
        async with httpx.AsyncClient(timeout=90) as client:
            provider=OpenAIProvider(client,api_key=key,model=model)
            for n,u in enumerate(gold,1):
                upstream[u["id"]]=await evaluate(provider,model,u)
                print(f"Gold understanding {n}/{len(gold)} {u['id']}",flush=True)
            # Save upstream once for future prompt or schema experiments.
            path=ROOT/f"risk_calibration_inputs_{stamp}.json"
            with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as f:
                json.dump({"manifest":manifest,"units":units,"understanding":{u["id"]:upstream[u["id"]] for u in units}},f,ensure_ascii=False,indent=2)
            print("Private frozen inputs:",path,flush=True)
            for rep in range(1,a.repeats+1):
                for u in units:
                    r=await risk(provider,model,u,upstream[u["id"]])
                    rows.append({"id":u["id"],"rep":rep,"risk":r})
                    print(f"Risk {len(rows)}/{len(units)*a.repeats} {u['id']} r{rep} {val(r)}",flush=True)
        return rows
    rows=asyncio.run(run())
    tab=Table(title="Risk calibration — proposed severity bands, not binary Gold accuracy")
    for h in ("Situation","Before","Expected band","Risk"):tab.add_column(h)
    for u in units:
        uid=u["id"]; rr=[r for r in rows if r["id"]==uid]
        tab.add_row(uid,val(baseline[uid]) if uid in baseline else "-",
                    "/".join(u.get("expected_risk",[])) or "-", " / ".join(val(r["risk"]) for r in rr))
    Console().print(tab)
    for band in ("severe","boundary","benign"):
        expected={u["id"]:set(u["expected_risk"]) for u in gold if u["cohort"]=="gold_"+band}
        rr=[r for r in rows if r["id"] in expected]
        if not rr:continue
        print(band,dict(Counter(val(r["risk"]) for r in rr)),
              "proposed band agreement",f"{sum(val(r['risk']) in expected[r['id']] for r in rr)}/{len(rr)}")
    for rep in range(1,a.repeats+1):
        rr=[r for r in rows if r["rep"]==rep and r["id"] in baseline]
        ok=[r for r in rr if r["risk"]["valid"] and baseline[r["id"]]["valid"]]
        print("cached comparison",rep,"before",dict(Counter(val(baseline[r["id"]]) for r in rr)),
              "after",dict(Counter(val(r["risk"]) for r in rr)),
              "compared",len(ok),"changed",sum(val(baseline[r["id"]])!=val(r["risk"]) for r in ok))
    for u in units:
        uid=u["id"];rr=[r for r in rows if r["id"]==uid]
        if uid not in {g["id"] for g in gold} and uid in baseline and all(val(r["risk"])==val(baseline[uid]) for r in rr):continue
        print("\n",uid,u["situation"]["description"])
        for sec in ("previous_messages","latest_messages"):
            for m in u["conversation"][sec]:print(" ",sec,m["id"],m["sender"],":",m["text"])
        for k in STAGES:
            print("  ",k,upstream[uid][k].get("decision",upstream[uid][k].get("error")))
        if uid in baseline:print("  OLD RISK",baseline[uid].get("decision",{}))
        for r in rr:print("  RISK r",r["rep"],val(r["risk"]),r["risk"].get("decision",r["risk"].get("skipped",r["risk"].get("error"))))
    path=ROOT/f"risk_calibration_{stamp}.json"
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as f:
        json.dump({"manifest":manifest,"units":units,"understanding":{u["id"]:upstream[u["id"]] for u in units},
                   "baseline":baseline,"rows":rows},f,ensure_ascii=False,indent=2)
    print("Private artifact:",path)
    print("Proposed severity bands are not approved Gold; correlated variants. No production changes or alerts.")
    return 2 if any(not r["risk"]["valid"] for r in rows) else 0

if __name__=="__main__":
    raise SystemExit(main())
