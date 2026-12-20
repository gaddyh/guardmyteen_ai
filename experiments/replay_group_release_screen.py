"""Offline group-only paired release screening on frozen week cache (no writes to source)."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sqlite3

import httpx
from rich.console import Console
from rich.table import Table

from experiments.replay_gold_filter import verify_model
from experiments.replay_parent_message import PROMPTS, decision_schema, notification_route
from experiments.replay_se01_fewshot import BASE, CANDIDATE, EXAMPLE_SUFFIX
from experiments.replay_universal_echo import read_source, SCHEMA_SHA
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = Path("datasets/private")
ARMS = {BASE: PROMPTS[BASE], CANDIDATE: PROMPTS[BASE] + EXAMPLE_SUFFIX}
QUOTAS = {"historical_security": 15, "historical_exposure": 20,
          "echo_only": 5, "historical_both_negative": 10}

def adapt_snapshot(raw):
    """Approximate a group burst from ordered legacy messages; original boundary is unknown."""
    snap = json.loads(raw)
    ctx = snap["context"]
    name = ctx.get("monitored_child_name") or ctx.get("monitored_child")
    messages = snap["messages"]
    if ctx.get("chat_type") != "group" or not isinstance(name, str) or not name.strip():
        raise ValueError("Missing group or monitored identity")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 50:
        raise ValueError("Outside production window size")
    participants = {}
    latest = []
    for idx, m in enumerate(messages, 1):
        sender = m.get("sender")
        if not isinstance(sender, str) or not sender:
            raise ValueError("Missing sender")
        if m.get("is_monitored_child") is True:
            sender = name + " (monitored child)"
        elif sender == name and "is_monitored_child" not in m:
            raise ValueError("Ambiguous sender identity")
        else:
            sender = participants.setdefault(sender, f"P{len(participants)+1}")
        row = {"id": f"M{idx}", "sender": sender, "text": m.get("text") or ""}
        for k in ("date", "time"):
            if k in m:
                row[k] = m[k]
        latest.append(row)
    context = {"chat_type": "group", "monitored_child_name": name}
    for k in ("chat_name", "local_datetime"):
        if k in ctx:
            context[k] = ctx[k]
    if not any(m["text"].strip() for m in latest):
        raise ValueError("No visible text")
    # Keep a useful recent segment even for short historical windows.
    n_previous = 10 if len(latest) >= 20 else 5 if len(latest) >= 10 else 0
    return json.dumps({"context": context, "previous_messages": latest[:n_previous],
                       "latest_messages": latest[n_previous:]}, ensure_ascii=False)

def sample(source, history, seed):
    meta, rows, digest = read_source(source)
    with sqlite3.connect(history.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        hm = dict(db.execute("SELECT key,value FROM meta"))
        expected = {"source_hash": digest, "model": meta.get("model"),
                    "prompt_sha": hashlib.sha256(PROMPTS["intent-general"].encode()).hexdigest(),
                    "schema_sha": SCHEMA_SHA}
        if hm != expected:
            raise ValueError("Historical intent-general cache does not match frozen source/model/schema")
        rr = {r["id"]: dict(r) for r in db.execute("SELECT * FROM results")}
        ee = {r["id"]: dict(r) for r in db.execute("SELECT * FROM exposure")}
    pools = {k: [] for k in QUOTAS}
    excluded = Counter()
    seen = set()
    for r in rows:
        if r["channel"] != "group":
            continue
        h, e = rr.get(r["id"]), ee.get(r["id"])
        if (not h or h.get("error") or h.get("decision") not in (0,1)
                or h.get("type_consistent") != 1 or not e or e["status"] != "matched"
                or e["decision"] not in (0,1) or r["echo"] not in (0,1)):
            excluded["unresolved_historical_decision"] += 1
            continue
        echo_any = bool(r["echo"] or e["decision"])
        if h["decision"]:
            if h["notification_type"] not in ("security", "exposure"):
                excluded["unresolved_historical_route"] += 1
                continue
            stratum = "historical_" + h["notification_type"]
        else:
            stratum = "echo_only" if echo_any else "historical_both_negative"
        try:
            snapshot = adapt_snapshot(r["snapshot"])
        except (ValueError, KeyError, TypeError, AttributeError):
            excluded["unadaptable_snapshot"] += 1
            continue
        sha = hashlib.sha256(snapshot.encode()).hexdigest()
        if sha in seen:
            excluded["duplicate_snapshot"] += 1
            continue
        seen.add(sha)
        pools[stratum].append({"id": r["id"], "stratum": stratum, "snapshot": snapshot,
                                "sha256": sha, "historical_u": h["notification_type"] or "no_update",
                                "echo_security": bool(r["echo"]), "echo_exposure": bool(e["decision"])})
    sizes = {k: len(v) for k,v in pools.items()}
    rng = random.Random(seed)
    selected = []
    for k,n in QUOTAS.items():
        if sizes[k] < n:
            raise ValueError(f"Not enough eligible cases for fixed quotas: {sizes}; excluded={dict(excluded)}")
        pool = sorted(pools[k], key=lambda r: r["sha256"])
        rng.shuffle(pool)
        if k in ("historical_security", "historical_exposure"):
            # Retain known Echo-positive controls before random historical positives.
            pool.sort(key=lambda r: not (r["echo_security"] or r["echo_exposure"]))
        selected.extend(pool[:n])
    return meta, digest, selected, sizes, dict(excluded)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT/"echo_replay_7d.sqlite")
    p.add_argument("--history", type=Path, default=ROOT/"echo_replay_intent_general.sqlite")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.concurrency < 1 or any(not f.is_file() or not f.resolve().is_relative_to(ROOT.resolve())
                                    for f in (args.source,args.history)):
        p.error("Use existing local replay SQLite files in datasets/private; positive concurrency")
    try:
        meta, digest, cases, sizes, excluded = sample(args.source,args.history,args.seed)
        model = os.getenv("OPENAI_MODEL") or meta.get("model")
        if not model or model != meta.get("model"):
            raise ValueError("Use original replay model")
    except (ValueError, OSError, sqlite3.Error, KeyError) as exc:
        p.error(str(exc) if isinstance(exc,ValueError) else type(exc).__name__)
    manifest = {"model":model,"seed":args.seed,"source_hash":digest,
                "period":[meta["start"],meta["end"]],"channel":"group",
                "input_adapter":"approximate group split: first 10 if >=20 messages, first 5 if 10-19, otherwise 0; remaining latest; no invented times",
                "historical_labels":"historical routing only, not ground truth",
                "pool_sizes":sizes,"excluded":excluded,"selected":dict(Counter(c["stratum"] for c in cases)),
                "arms":{a:hashlib.sha256(v.encode()).hexdigest() for a,v in ARMS.items()},
                "calls":len(cases)*len(ARMS),
                "sample":[{k:v for k,v in c.items() if k not in ("id","snapshot")} for c in cases]}
    print(json.dumps({k:v for k,v in manifest.items() if k!="sample"},indent=2))
    if args.dry_run:
        return 0
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        p.error("Set OPENAI_API_KEY locally")
    async def run():
        semaphore = asyncio.Semaphore(args.concurrency)
        done = 0
        async with httpx.AsyncClient(timeout=90) as client:
            provider = OpenAIProvider(client,api_key=key,model=model)
            async def one(c):
                nonlocal done
                async with semaphore:
                    result = {"id":c["id"],"stratum":c["stratum"],"arms":{}}
                    order = list(ARMS)
                    if int(c["sha256"][-1],16)%2:
                        order.reverse()
                    snapshot = json.loads(c["snapshot"])
                    latest_ids = {m["id"] for m in snapshot["latest_messages"]}
                    ids = latest_ids | {m["id"] for m in snapshot["previous_messages"]}
                    for arm in order:
                        try:
                            q = await provider.complete_structured(prompt=ARMS[arm],data=c["snapshot"],
                                        decision_type=decision_schema(BASE),schema_name="analysis_decision")
                            verify_model(q,model)
                            d=q.decision
                            actual=d.model_dump()
                            route=notification_route(actual)
                            ev=d.evidence_message_ids
                            valid=bool(d.reason.strip()) and len(ev)==len(set(ev)) and set(ev)<=ids and (
                                not d.parent_should_know or bool(set(ev) & latest_ids))
                            consistent=route!="inconsistent" and (
                                bool(d.parent_message and re.search(r"[א-ת]",d.parent_message))
                                if d.parent_should_know else d.parent_message is None)
                            result["arms"][arm]={"actual":actual,"route":route,
                                "evidence_valid":valid,"consistent":consistent,"model":q.model}
                        except (ProviderError,ValueError,KeyError,TypeError) as exc:
                            result["arms"][arm]={"error":type(exc).__name__}
                    done+=1
                    print(f"{done}/{len(cases)} paired windows",flush=True)
                    return result
            return await asyncio.gather(*(one(c) for c in cases))
    results=asyncio.run(run())
    console=Console()
    table=Table(title="Group release screen — observed routes, not ground truth")
    for name in ("Stratum","Arm","Security","Exposure","No update","Errors","Invalid evidence","Inconsistent"):
        table.add_column(name)
    for scope in (*QUOTAS,"all"):
        for arm in ARMS:
            rr=[r["arms"][arm] for r in results if scope=="all" or r["stratum"]==scope]
            counts=Counter(d.get("route","error") for d in rr)
            table.add_row(scope,arm,*(str(counts[x]) for x in ("security","exposure","no_update","error")),
                          str(sum(d.get("evidence_valid") is False for d in rr)),
                          str(sum(d.get("consistent") is False for d in rr)))
    console.print(table)
    changes=[]
    for c,r in zip(cases,results):
        old,new=(r["arms"][a] for a in ARMS)
        if (old.get("route")!=new.get("route") or any("error" in d or
                 d.get("consistent") is False or d.get("evidence_valid") is False for d in (old,new))):
            changes.append(r)
            print(r["stratum"],r["id"],old.get("route",old.get("error")),"->",new.get("route",new.get("error")))
            for name, d in ((BASE,old),(CANDIDATE,new)):
                if "actual" in d:
                    print(" ",name,":",d["actual"]["reason"])
                    print("   draft (UNSENT):",d["actual"]["parent_message"])
            evidence=set().union(*(set(d.get("actual",{}).get("evidence_message_ids",[])) for d in (old,new)))
            snap = json.loads(c["snapshot"])
            for section in ("previous_messages", "latest_messages"):
                for m in snap[section]:
                    if m["id"] in evidence:
                        print(" ",section,m["id"],m["sender"],":",m["text"])
    print("Review route changes:",len(changes),"; historical labels are NOT correctness labels.")
    print("No production writes, no notifications. Review disagreements before cutover.")
    path=ROOT/f"group_release_screen_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as f:
        json.dump({"manifest":manifest,"cases":cases,"results":results,"changes":changes},f,ensure_ascii=False,indent=2)
    print("Private artifact:",path)
    return 2 if any("error" in d for r in results for d in r["arms"].values()) else 0

if __name__=="__main__":
    raise SystemExit(main())
