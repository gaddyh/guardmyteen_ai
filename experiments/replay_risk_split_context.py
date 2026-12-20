"""Frozen paired Risk split replay: explain the three input assessments only."""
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

from experiments import replay_risk_split as base
from experiments import replay_risk_split_behavior as previous
from experiments.replay_gold_filter import verify_model
from experiments.replay_message_mapping import sha
from experiments.replay_parallel_understanding import STAGES, valid
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = base.ROOT
ADDITION = (
    "You receive three assessments of the same focal situation:\n"
    "- identity_assessment (Identity): the monitored teen's role in the conversation and "
    "in the event itself. Use event_role to understand who is affected or involved; "
    "conversation_role alone does not establish involvement in the event.\n"
    "- reality_assessment (Reality): whether the focal event occurred, is ongoing, is planned, "
    "is hypothetical, or is unclear. Use it to understand the status of the event in reality. "
    "A reported event is not independently verified.\n"
    "- communication_mode_assessment (Communication Mode): whether focal communication "
    "is literal, joking, exaggerated, sarcastic, or unclear. Use it to interpret the statements. "
    "A communicative action can have occurred even when its wording is nonliteral.\n\n"
)
PROMPTS = {axis: ADDITION + original for axis, original in previous.PROMPTS.items()}


def load_source(path, model, rep):
    src = json.loads(path.read_text(encoding="utf-8"))
    m = src["manifest"]
    if (m["model"] != model or m["prompt_sha256"] != {k:sha(v) for k,v in previous.PROMPTS.items()}
            or m["prompts"] != previous.PROMPTS):
        raise ValueError("Expected harm-as-behavior prompts and same model")
    original = Path(m["source"])
    if not original.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Original split must be in private directory")
    if hashlib.sha256(original.read_bytes()).hexdigest() != m["source_sha256"]:
        raise ValueError("Original split hash mismatch")
    units, up, old_risk, prior_baseline = previous.load_source(original, model, m["baseline_rep"])
    if units != src["units"] or up != src["understanding"] or old_risk != src["old_risk"] or prior_baseline != src["baseline"]:
        raise ValueError("Harm-as-behavior inputs differ from frozen split")
    ids = {u["id"] for u in units}
    selected = [r for r in src["rows"] if r["rep"] == rep]
    baseline = {r["id"]:r for r in selected}
    if set(baseline) != ids or len(selected) != len(ids):
        raise ValueError("Incomplete or duplicate split baseline")
    for u in units:
        for axis in base.AXES:
            r = baseline[u["id"]][axis]
            if r.get("valid") and (not base.axis_valid(u, axis, r["decision"])
                                   or r["value"] != r["decision"][base.AXES[axis][0]]):
                raise ValueError("Invalid cached split result")
    return units, up, old_risk, baseline


async def assess(provider, model, unit, axis, data):
    try:
        q = await provider.complete_structured(prompt=PROMPTS[axis],
                data=json.dumps(data, ensure_ascii=False), decision_type=base.schema(unit, axis),
                schema_name=axis+"_assessment")
        verify_model(q, model)
        d = q.decision.model_dump()
        return {"valid":base.axis_valid(unit,axis,d), "decision":d, "model":q.model,
                "value":d[base.AXES[axis][0]], "input_tokens":q.input_tokens, "output_tokens":q.output_tokens}
    except (ProviderError, ValueError, KeyError, TypeError) as exc:
        return {"valid":False, "error":type(exc).__name__}


async def evaluate(provider, model, unit, up):
    for k in STAGES:
        if not up[k].get("valid") or not valid(unit,k,up[k]["decision"]):
            return {axis:{"valid":False,"skipped":"invalid "+k} for axis in base.AXES}
    data = base.data_for(unit, up)
    results = await asyncio.gather(*(assess(provider,model,unit,axis,data) for axis in base.AXES))
    return dict(zip(base.AXES,results))


def value(item):
    return base.value(item)


def report(units, old_risk, baseline, rows):
    tab = Table(title="Paired input assessment explanations — same frozen input and schema")
    for h in ("Situation","Old risk","Severity before → after","Likelihood before → after"):
        tab.add_column(h)
    by_id = {u["id"]:u for u in units}
    for r in rows:
        uid = r["id"]
        b = baseline[uid]
        tab.add_row(uid+(f" r{r['rep']}" if r["rep"] != 1 else ""),value(old_risk[uid]),
                    f"{value(b['severity'])} → {value(r['severity'])}",
                    f"{value(b['likelihood'])} → {value(r['likelihood'])}")
    Console().print(tab)
    for rep in sorted({r["rep"] for r in rows}):
        rr = [r for r in rows if r["rep"] == rep]
        for i,axis in enumerate(base.AXES):
            usable = [r for r in rr if baseline[r["id"]][axis].get("valid") and r[axis].get("valid")]
            scored = [r for r in usable if r["id"] in base.EXPECTED]
            counts = Counter((value(baseline[r["id"]][axis]),value(r[axis])) for r in usable)
            before = sum(value(baseline[r["id"]][axis]) in base.EXPECTED[r["id"]][i] for r in scored)
            after = sum(value(r[axis]) in base.EXPECTED[r["id"]][i] for r in scored)
            print(axis,"rep",rep,"paired",len(usable),"unresolved",len(rr)-len(usable),
                  "changed",sum(x!=y for x,y in counts.elements()),"transitions",dict(counts))
            print("  before",dict(Counter(value(baseline[r["id"]][axis]) for r in rr)),
                  "after",dict(Counter(value(r[axis]) for r in rr)))
            print("  same proposed labels, paired agreement",f"{before}/{len(scored)} → {after}/{len(scored)}")
        print("joint baseline",dict(Counter((value(baseline[r["id"]]["severity"]),value(baseline[r["id"]]["likelihood"])) for r in rr)))
        print("joint candidate",dict(Counter((value(r["severity"]),value(r["likelihood"])) for r in rr)))
    for r in rows:
        uid = r["id"]
        b = baseline[uid]
        if not any(value(b[axis]) != value(r[axis]) for axis in base.AXES) and uid not in {
            "axis-ongoing-literal","direct-threat/S1","secrecy-request/S1","password-harassment/S1",
            "gold/private/ED01_POS","gold/private/ED03_POS","gold/private/HA01_BOUNDARY_POS","gold/private/HA01_POS"
        } and not uid.startswith("gold/"):
            continue
        print("\n",uid,"r",r["rep"],by_id[uid]["situation"]["description"])
        for axis in base.AXES:
            print(" ",axis,"before",b[axis].get("decision",b[axis].get("error",b[axis].get("skipped"))))
            print(" ",axis,"after ",r[axis].get("decision",r[axis].get("error",r[axis].get("skipped"))))
    print("Review whether both axes describe the same harm; do not apply an alert policy here.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="Previous risk_split_behavior report")
    p.add_argument("--baseline-rep", type=int, default=1)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    model = os.getenv("OPENAI_MODEL")
    if not model or min(a.repeats,a.baseline_rep)<1 or not a.source.resolve().is_relative_to(ROOT.resolve()):
        p.error("Set OPENAI_MODEL, use a private source and positive repeats")
    try:
        units, up, old_risk, baseline = load_source(a.source,model,a.baseline_rep)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(f"Invalid paired source: {type(exc).__name__}: {exc}")
    manifest = {"model":model,"source":str(a.source),"source_sha256":hashlib.sha256(a.source.read_bytes()).hexdigest(),
                "baseline_rep":a.baseline_rep,"units":len(units),"repeats":a.repeats,
                "calls_max":2*len(units)*a.repeats,"upstream_calls":0,"addition":ADDITION,
                "baseline_prompt_sha256":{k:sha(v) for k,v in previous.PROMPTS.items()},
                "prompts":PROMPTS,"prompt_sha256":{k:sha(v) for k,v in PROMPTS.items()},
                "expectations":base.EXPECTED,"expectations_note":"Same proposed diagnostics; not approved Gold"}
    print(json.dumps(manifest,indent=2))
    if a.dry_run: return 0
    key = os.getenv("OPENAI_API_KEY")
    if not key: p.error("Set OPENAI_API_KEY locally")
    async def run():
        rows = []
        async with httpx.AsyncClient(timeout=90) as client:
            provider = OpenAIProvider(client,api_key=key,model=model)
            for rep in range(1,a.repeats+1):
                for u in units:
                    axes = await evaluate(provider,model,u,up[u["id"]])
                    rows.append({"id":u["id"],"rep":rep,**axes})
                    print(f"{len(rows)}/{len(units)*a.repeats} {u['id']} {value(axes['severity'])} / {value(axes['likelihood'])}",flush=True)
        return rows
    rows = asyncio.run(run())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    path = ROOT/f"risk_split_context_{stamp}.json"
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as f:
        json.dump({"manifest":manifest,"units":units,"understanding":up,"old_risk":old_risk,
                   "baseline":baseline,"rows":rows},f,ensure_ascii=False,indent=2)
    report(units,old_risk,baseline,rows)
    print("Private artifact:",path)
    print("Offline only. No upstream calls or production changes. Not approved Gold.")
    return 2 if any(not r[k]["valid"] for r in rows for k in base.AXES) else 0


if __name__ == "__main__":
    raise SystemExit(main())
