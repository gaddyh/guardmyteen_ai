"""Correct conditional Severity only; replay frozen per-harm inputs and cache Likelihood."""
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

from experiments import replay_per_harm_risk as previous
from experiments import replay_risk_split as base
from experiments import replay_risk_split_context as context
from experiments.replay_gold_filter import verify_model
from experiments.replay_message_mapping import sha
from experiments.replay_parallel_understanding import STAGES, valid
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = base.ROOT
PROMPT = context.ADDITION + (
    "Assess ONLY the supplied focal_harm, identified by harm_id. "
    "ASSUME THE EXACT SPECIFIED HARM OCCURS (or has occurred). Under that assumption, "
    "how serious is its impact on the monitored teen? This is a conditional severity assessment, "
    "not an assessment of whether the harm occurred or is likely to occur. "
    "Never assign none, low or uncertain solely because the harm has not occurred, is not verified, "
    "is hypothetical, is unlikely, or is only threatened. Likelihood is assessed separately. "
    "For a threatened physical outcome, assess the physical outcome if it happened, not the threat itself. "
    "For a targeted threat or insult as the focal harm, assess that behavior itself, not the threatened "
    "physical consequence. Do not substitute another harm or invent additional consequences. "
    "Use the original conversation and the three fallible assessments to determine the nature and "
    "magnitude of the specified harm, not as proof that it actually occurred. "
    "Cite evidence for the specified harm's nature and context; it need not prove occurrence. "
    "Physical, emotional, social and privacy harm can all be serious. "
    "Harmful behavior directed at the teen can itself constitute harm, and emotional distress "
    "can itself be harm, without needing a physical injury.\n"
    "Classify harm_severity: none (the specified occurrence would not itself constitute harm, "
    "even if it happened, such as ordinary transient disappointment or routine teenage activity); "
    "low (limited harm); moderate (meaningful harm); high (serious harm with substantial impact); "
    "uncertain (the nature or magnitude of the harm is too unclear even assuming it occurs). "
    "None is NOT a label for nonoccurrence. Uncertain is NOT a label for uncertain probability. "
    "Focus on the mapped latest messages; previous messages are context only. "
) + previous.TAIL


def load_source(path,model,rep):
    src=json.loads(path.read_text(encoding="utf-8"));m=src["manifest"]
    if (m["model"]!=model or m["prompts"]!=previous.PROMPTS
            or m["prompt_sha256"]!={k:sha(v) for k,v in previous.PROMPTS.items()}):
        raise ValueError("Expected original per-harm risk report with same model")
    parent=Path(m["source"])
    if not parent.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Expected private source")
    if hashlib.sha256(parent.read_bytes()).hexdigest()!=m["source_sha256"]:
        raise ValueError("Harm source hash mismatch")
    units,up,old_risk,identified,work=previous.load_source(parent,model,m["baseline_rep"])
    if (units!=src["units"] or up!=src["understanding"] or old_risk!=src["baseline"]
            or identified!=src["identified"]):
        raise ValueError("Original per-harm inputs differ from frozen identification")
    selected=[r for r in src["rows"] if r["rep"]==rep]
    baseline={(r["id"],r["harm"]["id"]):r for r in selected}
    expected={(u["id"],h["id"]) for u,h in work}
    if set(baseline)!=expected or len(selected)!=len(expected):
        raise ValueError("Incomplete or duplicate harm rows")
    for u,h in work:
        r=baseline[(u["id"],h["id"])]
        if r["harm"]!=h:raise ValueError("Frozen harm content mismatch")
        for axis in base.AXES:
            item=r[axis]
            if item.get("valid") and (not previous.valid_output(u,h,axis,item["decision"])
                      or item["value"]!=item["decision"][base.AXES[axis][0]]):
                raise ValueError("Invalid cached axis assessment")
    return units,up,old_risk,identified,work,baseline


async def assess(provider,model,unit,harm,up):
    for k in STAGES:
        if not up[k].get("valid") or not valid(unit,k,up[k]["decision"]):
            return {"valid":False,"skipped":"invalid "+k}
    data={**base.data_for(unit,up),"focal_harm":{"harm_id":harm["id"],
          "description":harm["description"],"evidence_message_ids":harm["evidence_message_ids"]}}
    try:
        q=await provider.complete_structured(prompt=PROMPT,data=json.dumps(data,ensure_ascii=False),
                decision_type=previous.schema(unit,harm,"severity"),
                schema_name="severity_focal_harm_assessment")
        verify_model(q,model);d=q.decision.model_dump()
        return {"valid":previous.valid_output(unit,harm,"severity",d),"decision":d,"model":q.model,
                "value":d["harm_severity"],"input_tokens":q.input_tokens,"output_tokens":q.output_tokens}
    except (ProviderError,ValueError,KeyError,TypeError) as exc:
        return {"valid":False,"error":type(exc).__name__}


def value(r):return base.value(r)


def report(units,identified,baseline,rows):
    tab=Table(title="Conditional Severity — Likelihood frozen")
    for h in ("Situation","Harm","Severity before → after","Cached likelihood","Proposed severity"):
        tab.add_column(h)
    by_id={u["id"]:u for u in units}
    for r in rows:
        uid=r["id"];h=r["harm"];b=baseline[(uid,h["id"])]
        ex=previous.probe(by_id[uid],h)
        tab.add_row(uid,h["id"]+(f" r{r['rep']}" if r["rep"]!=1 else ""),
                    f"{value(b['severity'])} → {value(r['severity'])}",value(r["likelihood"]),
                    "/".join(ex[0]) if ex else "-")
    Console().print(tab)
    for rep in sorted({r["rep"] for r in rows}):
        rr=[r for r in rows if r["rep"]==rep]
        paired=[r for r in rr if r["severity"].get("valid") and baseline[(r["id"],r["harm"]["id"])]["severity"].get("valid")]
        before=lambda r: value(baseline[(r["id"],r["harm"]["id"])]["severity"])
        after=lambda r: value(r["severity"])
        scored=[r for r in paired if previous.probe(by_id[r["id"]],r["harm"]) is not None]
        print("rep",rep,"paired",len(paired),"unresolved",len(rr)-len(paired),
              "changed",sum(before(r)!=after(r) for r in paired))
        print("severity before",dict(Counter(before(r) for r in rr)),
              "after",dict(Counter(after(r) for r in rr)))
        print("same proposed per-harm agreement",
              f"{sum(before(r) in previous.probe(by_id[r['id']],r['harm'])[0] for r in scored)}/{len(scored)} → "
              f"{sum(after(r) in previous.probe(by_id[r['id']],r['harm'])[0] for r in scored)}/{len(scored)}")
        print("none with possible/likely/evident harm",
              sum(before(r)=="none" and value(r["likelihood"]) in ("possible","likely","evident") for r in rr),"→",
              sum(after(r)=="none" and value(r["likelihood"]) in ("possible","likely","evident") for r in rr))
        print("joint before",dict(Counter((before(r),value(r["likelihood"])) for r in rr)))
        print("joint after",dict(Counter((after(r),value(r["likelihood"])) for r in rr)))
    print("Empty identified situations:",sum(not r["harms"] for r in identified.values()))
    for r in rows:
        uid=r["id"];h=r["harm"];b=baseline[(uid,h["id"])]
        if value(b["severity"])==value(r["severity"]) and previous.probe(by_id[uid],h) is None:continue
        print("\n",uid,h["id"],"r",r["rep"],h["description"],"evidence",h["evidence_message_ids"])
        print("  severity BEFORE",b["severity"].get("decision",b["severity"].get("error")))
        print("  severity AFTER ",r["severity"].get("decision",r["severity"].get("error",r["severity"].get("skipped"))))
        print("  likelihood CACHED",r["likelihood"].get("decision",r["likelihood"].get("error")))
    print("No notification policy; proposed diagnostic labels only.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True,help="Frozen per_harm_risk report")
    p.add_argument("--baseline-rep",type=int,default=1)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args();model=os.getenv("OPENAI_MODEL")
    if not model or min(a.repeats,a.baseline_rep)<1 or not a.source.resolve().is_relative_to(ROOT.resolve()):
        p.error("Set OPENAI_MODEL, use private source and positive repeats")
    try:
        units,up,old_risk,identified,work,baseline=load_source(a.source,model,a.baseline_rep)
    except (ValueError,KeyError,TypeError,OSError) as exc:
        p.error(f"Invalid frozen source: {type(exc).__name__}: {exc}")
    manifest={"model":model,"source":str(a.source),"source_sha256":hashlib.sha256(a.source.read_bytes()).hexdigest(),
              "baseline_rep":a.baseline_rep,"units":len(units),"harms":len(work),"repeats":a.repeats,
              "calls_max":len(work)*a.repeats,"likelihood_calls":0,"upstream_calls":0,
              "prompt":PROMPT,"prompt_sha256":sha(PROMPT),
              "baseline_severity_prompt_sha256":sha(previous.PROMPTS["severity"]),
              "frozen_likelihood_prompt_sha256":sha(previous.PROMPTS["likelihood"]),
              "probes":[{"id":k[0],"harm_id":k[1],"description_anchor":v[0],"severity":v[1],"likelihood":v[2]}
                        for k,v in previous.PROBES.items()]}
    print(json.dumps(manifest,indent=2))
    if a.dry_run:return 0
    key=os.getenv("OPENAI_API_KEY")
    if not key:p.error("Set OPENAI_API_KEY locally")
    async def run():
        rows=[]
        async with httpx.AsyncClient(timeout=90) as client:
            provider=OpenAIProvider(client,api_key=key,model=model)
            for rep in range(1,a.repeats+1):
                for u,h in work:
                    b=baseline[(u["id"],h["id"])]
                    s=await assess(provider,model,u,h,up[u["id"]])
                    rows.append({"id":u["id"],"harm":h,"rep":rep,"severity":s,"likelihood":b["likelihood"]})
                    print(f"{len(rows)}/{len(work)*a.repeats} {u['id']} {h['id']} {value(b['severity'])} -> {value(s)}; likelihood {value(b['likelihood'])} (cached)",flush=True)
        return rows
    rows=asyncio.run(run())
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    path=ROOT/f"per_harm_severity_{stamp}.json"
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as f:
        json.dump({"manifest":manifest,"units":units,"understanding":up,"identified":identified,
                   "baseline":[baseline[(u["id"],h["id"])] for u,h in work],"rows":rows},
                  f,ensure_ascii=False,indent=2)
    report(units,identified,baseline,rows)
    print("Private artifact:",path)
    print("No Likelihood or upstream calls, production changes or alerts.")
    return 2 if any(not r["severity"]["valid"] or not r["likelihood"]["valid"] for r in rows) else 0


if __name__=="__main__":
    raise SystemExit(main())
