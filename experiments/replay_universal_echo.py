"""Replay final U on the exact cached Echo snapshots, without changing the cache.

Optional --attach-exposure reads only matching historical exposure assessments
from Echo Postgres. All artifacts are local and sensitive. No notifications.
"""
import argparse
import asyncio
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

import httpx
from experiments.replay_echo import PROMPT_SHA, evidence_check
from experiments.replay_parent_message import (
    PROMPTS, NotificationTypeDecision, notification_route,
)
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

PROMPT = PROMPTS["notification-type"]
SCHEMA_SHA = hashlib.sha256(json.dumps(NotificationTypeDecision.model_json_schema(),
                                     sort_keys=True).encode()).hexdigest()
PROMPT_HASH = hashlib.sha256(PROMPT.encode()).hexdigest()
EXPOSURE_SQL = """
SELECT s.id::text AS security_id, e.id::text AS exposure_id,
       e.significant_exposure
FROM guard_simple_assessments s
JOIN guard_exposure_assessments e
  ON e.child_user_id = s.child_user_id
 AND e.connection_id = s.connection_id
 AND e.chat_id = s.chat_id
 AND e.window_start = s.window_start
 AND e.window_end = s.window_end
 AND e.input_message_ids = s.input_message_ids
 AND e.input_content_hash = s.input_content_hash
WHERE s.id::text = ANY(%s) AND s.input_content_hash IS NOT NULL
ORDER BY s.id, e.id
"""


def read_source(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        meta = dict(db.execute("SELECT key,value FROM meta"))
        if meta.get("prompt_sha") != PROMPT_SHA or meta.get("input_mode") != "exact_echo_snapshot":
            raise ValueError("Use original frozen U exact Echo snapshot cache")
        rows = [dict(r) for r in db.execute("""
            SELECT c.*, r.decision AS old_u, r.error AS old_u_error
            FROM cases c LEFT JOIN results r USING(id) ORDER BY c.created_at,c.id
        """)]
    if not rows:
        raise ValueError("Empty source cache")
    digest = hashlib.sha256()
    for r in rows:
        digest.update(json.dumps([r["id"], r["channel"], r["echo"], r["snapshot"],
                                  r["old_u"], r["old_u_error"]], ensure_ascii=False).encode())
        digest.update(b"\n")
    return meta, rows, digest.hexdigest()


def open_output(path, source_hash, model, prompt_hash=PROMPT_HASH):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    with db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS results(
              id TEXT PRIMARY KEY, decision INTEGER, notification_type TEXT, error TEXT,
              reason TEXT, parent_message TEXT, evidence TEXT, evidence_valid INTEGER,
              type_consistent INTEGER, model TEXT, input_tokens INTEGER, output_tokens INTEGER,
              latency_ms INTEGER);
            CREATE TABLE IF NOT EXISTS exposure(id TEXT PRIMARY KEY, decision INTEGER, status TEXT);
        """)
        expected = {"source_hash": source_hash, "model": model,
                    "prompt_sha": prompt_hash, "schema_sha": SCHEMA_SHA}
        actual = dict(db.execute("SELECT key,value FROM meta"))
        if actual and actual != expected:
            raise ValueError("Output cache belongs to another source, model, prompt or schema")
        db.executemany("INSERT OR IGNORE INTO meta VALUES (?,?)", expected.items())
    return db


def match_exposure(group_ids, matches):
    by_id = {i: [] for i in group_ids}
    for r in matches:
        by_id[r["security_id"]].append(r)
    out = []
    for i, candidates in by_id.items():
        if len(candidates) != 1:
            out.append((i, None, "ambiguous" if candidates else "missing"))
        elif candidates[0]["significant_exposure"] is None:
            out.append((i, None, "unresolved"))
        else:
            out.append((i, int(candidates[0]["significant_exposure"]), "matched"))
    return out


def attach_exposure(db, rows):
    import psycopg
    from psycopg.rows import dict_row
    url = os.environ.get("ECHO_DATABASE_URL")
    if not url:
        raise ValueError("Set ECHO_DATABASE_URL locally for optional exposure matching")
    ids = [r["id"] for r in rows if r["channel"] == "group"]
    matches = []
    try:
        with psycopg.connect(url, row_factory=dict_row, connect_timeout=15) as pg:
            pg.execute("SET TRANSACTION READ ONLY")
            pg.execute("SET LOCAL statement_timeout = '60s'")
            for i in range(0, len(ids), 250):
                matches.extend(pg.execute(EXPOSURE_SQL, (ids[i:i+250],)).fetchall())
    except psycopg.Error as exc:
        raise ValueError(f"Read-only exposure matching failed: {type(exc).__name__}") from None
    results = match_exposure(ids, matches)
    with db:
        db.executemany("INSERT OR REPLACE INTO exposure VALUES (?,?,?)", results)
    print("Exposure matching:", dict(Counter(r[2] for r in results)))


async def run(db, rows, model, concurrency, limit, retry_errors, prompt=PROMPT):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY locally")
    existing = {r["id"]: r["error"] for r in db.execute("SELECT id,error FROM results")}
    todo = [r for r in rows if r["id"] not in existing or
            (retry_errors and existing[r["id"]] is not None)]
    if limit is not None:
        todo = todo[:limit]
    print(f"New calls: {len(todo)}; max concurrency={concurrency}", flush=True)
    lock = asyncio.Semaphore(concurrency)
    done = 0
    async with httpx.AsyncClient(timeout=90) as client:
        provider = OpenAIProvider(client, api_key=key, model=model)

        async def one(r):
            nonlocal done
            async with lock:
                started = time.monotonic()
                try:
                    snap = json.loads(r["snapshot"])
                    if not isinstance(snap["messages"], list) or not snap["messages"]:
                        raise ValueError("No messages")
                    c = await provider.complete_structured(
                        prompt=prompt, data=r["snapshot"], decision_type=NotificationTypeDecision,
                        schema_name="analysis_decision")
                    if c.model != model and not c.model.startswith(model + "-"):
                        raise ProviderError("Unexpected effective model")
                    d = c.decision
                    consistent = (notification_route(d.model_dump()) != "inconsistent" and
                                  (bool(d.parent_message and d.parent_message.strip())
                                   if d.parent_should_know else d.parent_message is None))
                    vals = (int(d.parent_should_know), d.notification_type, None, d.reason,
                            d.parent_message, json.dumps(d.evidence_message_ids),
                            int(evidence_check(r["snapshot"], d)), int(consistent),
                            c.model, c.input_tokens, c.output_tokens)
                except (ProviderError, ValueError, KeyError, TypeError) as exc:
                    vals = (None, None, type(exc).__name__, None, None, None, None, None,
                            None, None, None)
                with db:
                    db.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                               (r["id"], *vals, int((time.monotonic()-started)*1000)))
                done += 1
                if done % 25 == 0 or done == len(todo):
                    print(f"{done}/{len(todo)} completed attempts", flush=True)

        for i in range(0, len(todo), 100):
            await asyncio.gather(*(one(r) for r in todo[i:i+100]))


def comparisons(source, result, exposure):
    new = result.get("decision") if result and not result.get("error") else None
    # Keep detection and route separate. An invalid type is unresolved for route
    # comparisons; it is not a negative. Bad evidence is reported separately.
    route_ok = new is not None and result.get("type_consistent") == 1
    security = (int(new == 1 and result["notification_type"] == "security")
                if route_ok else None)
    exposed = (int(new == 1 and result["notification_type"] == "exposure")
               if route_ok else None)
    legacy_exposure = exposure.get("decision") if exposure else None
    old_any = (source["echo"] if source["channel"] == "private"
               else int(bool(source["echo"]) or bool(legacy_exposure))
               if legacy_exposure is not None else None)
    return {
        "Echo Security vs U Security": (source["echo"], security),
        "Echo Exposure vs U Exposure": (legacy_exposure, exposed)
            if source["channel"] == "group" else (None, None),
        "Echo any vs U any": (old_any, new),
        "Old U vs final U": (source["old_u"] if not source["old_u_error"] else None, new),
    }


def read_final_baseline(path, source_hash, model, rows):
    """Read previous final-U decisions and exact matched exposure labels, without writes."""
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        expected = {"source_hash": source_hash, "model": model,
                    "prompt_sha": PROMPT_HASH, "schema_sha": SCHEMA_SHA}
        if dict(db.execute("SELECT key,value FROM meta")) != expected:
            raise ValueError("Final U baseline does not match original source, model, prompt or schema")
        results = {r["id"]: dict(r) for r in db.execute("SELECT * FROM results")}
        exposures = [tuple(r) for r in db.execute("SELECT id,decision,status FROM exposure")]
    allowed = {r["id"] for r in rows}
    group_ids = {r["id"] for r in rows if r["channel"] == "group"}
    if not set(results) <= allowed or any(r[0] not in group_ids for r in exposures):
        raise ValueError("Unexpected IDs in final U baseline")
    return results, exposures


def final_pairs(previous, candidate):
    def detection(row):
        return row.get("decision") if row and not row.get("error") else None
    def route(row, kind):
        value = detection(row)
        if value is None or row.get("type_consistent") != 1:
            return None
        return int(value == 1 and row.get("notification_type") == kind)
    return {
        "Previous final U vs candidate any": (detection(previous), detection(candidate)),
        "Previous final U vs candidate Security": (route(previous, "security"), route(candidate, "security")),
        "Previous final U vs candidate Exposure": (route(previous, "exposure"), route(candidate, "exposure")),
    }


def report(db, rows, meta, output, baseline=None, arm="notification-type"):
    from rich.console import Console
    from rich.table import Table
    console = Console()
    results = {r["id"]: dict(r) for r in db.execute("SELECT * FROM results")}
    exposures = {r["id"]: dict(r) for r in db.execute("SELECT * FROM exposure")}
    table = Table(title="Historical agreement — not human-labeled confusion matrices")
    for col in ("Channel", "Comparison", "T/T", "T/F", "F/T", "F/F", "Compared", "Unavailable"):
        table.add_column(col)
    for channel in ("private", "group", "all"):
        selected = [r for r in rows if channel == "all" or r["channel"] == channel]
        for name in comparisons(rows[0], None, None):
            eligible = [r for r in selected if name != "Echo Exposure vs U Exposure" or r["channel"] == "group"]
            if not eligible:
                continue
            pairs = [comparisons(r, results.get(r["id"]), exposures.get(r["id"]))[name]
                     for r in eligible]
            c = Counter(pair for pair in pairs if None not in pair)
            n = sum(c.values())
            label = name if arm == "notification-type" else name.replace("final U", arm)
            table.add_row(channel, label, *(str(c[k]) for k in ((1,1),(1,0),(0,1),(0,0))),
                          str(n), str(len(eligible)-n))
        if baseline is not None:
            for name in final_pairs(None, None):
                pairs = [final_pairs(baseline.get(r["id"]), results.get(r["id"]))[name]
                         for r in selected]
                c = Counter(pair for pair in pairs if None not in pair)
                n = sum(c.values())
                table.add_row(channel, name, *(str(c[k]) for k in ((1,1),(1,0),(0,1),(0,0))),
                              str(n), str(len(selected)-n))
    console.print(table)
    types = Table(title=f"U outcomes — {arm}")
    for col in ("Channel", "Security", "Exposure", "No update", "Inconsistent", "Errors", "Pending", "Invalid evidence"):
        types.add_column(col)
    for channel in ("private", "group", "all"):
        c = Counter()
        for r in rows:
            if channel != "all" and r["channel"] != channel:
                continue
            d = results.get(r["id"])
            if d is None:
                c["pending"] += 1
            elif d["error"]:
                c["errors"] += 1
            else:
                c[notification_route({"parent_should_know": bool(d["decision"]),
                                      "notification_type": d["notification_type"]})
                  if d["type_consistent"] else "inconsistent"] += 1
                c["invalid"] += d["evidence_valid"] == 0
        types.add_row(channel, *(str(c[k]) for k in ("security","exposure","no_update",
                                                    "inconsistent","errors","pending","invalid")))
    console.print(types)
    print("Cached period:", meta["start"], "—", meta["end"])
    print("Exposure matches:", dict(Counter(r["status"] for r in exposures.values())),
          "; unlinked group windows excluded from old-any and exposure comparisons.")
    print("Tokens:", sum(r["input_tokens"] or 0 for r in results.values()),
          "/", sum(r["output_tokens"] or 0 for r in results.values()))
    # IDs and draft text are private. Save all rows for local disagreement review.
    out = output.with_suffix(".csv")
    fd = os.open(out, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["assessment_id","evaluation_id","channel","echo_security","echo_exposure",
                         "old_u","new_u","notification_type","evidence_valid","type_consistent",
                         "error","reason","parent_message","evidence"] + (
                             ["previous_final_u","previous_final_type","previous_final_error"]
                             if baseline is not None else []))
        for r in rows:
            d = results.get(r["id"], {})
            ex = exposures.get(r["id"], {})
            writer.writerow([r["id"],r["evaluation_id"],r["channel"],r["echo"],ex.get("decision"),
                             r["old_u"],d.get("decision"),d.get("notification_type"),d.get("evidence_valid"),
                             d.get("type_consistent"),d.get("error"),d.get("reason"),d.get("parent_message"),d.get("evidence")] + (
                                 [baseline.get(r["id"], {}).get(k) for k in ("decision","notification_type","error")]
                                 if baseline is not None else []))
    print(f"Private review CSV: {out}. No notifications or production writes.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("datasets/private/echo_replay_7d.sqlite"))
    p.add_argument("--db", type=Path)
    p.add_argument("--arm", choices=("notification-type", "intent-general"), default="notification-type")
    p.add_argument("--baseline-final", type=Path, help="Read-only previous final U cache, including exposure matches")
    p.add_argument("--attach-exposure", action="store_true")
    p.add_argument("--report", action="store_true", help="No model calls")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--retry-errors", action="store_true")
    a = p.parse_args()
    root = Path("datasets/private").resolve()
    if a.db is None:
        a.db = root / ("echo_replay_final_u.sqlite" if a.arm == "notification-type" else "echo_replay_intent_general.sqlite")
    prompt = PROMPTS[a.arm]
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    if (not a.source.resolve().is_relative_to(root) or not a.db.resolve().is_relative_to(root)
            or a.source.resolve() == a.db.resolve() or not a.source.is_file()):
        p.error("Use a distinct source and output inside datasets/private/")
    if a.baseline_final is not None and (not a.baseline_final.resolve().is_relative_to(root)
            or not a.baseline_final.is_file()
            or a.baseline_final.resolve() in (a.source.resolve(), a.db.resolve())):
        p.error("Use a distinct existing baseline-final DB inside datasets/private/")
    if a.attach_exposure and a.baseline_final is not None:
        p.error("Choose cached exposure matches or attach-exposure, not both")
    if a.concurrency < 1 or (a.limit is not None and a.limit < 1):
        p.error("Concurrency and limit must be positive")
    try:
        meta, rows, digest = read_source(a.source)
        model = os.getenv("OPENAI_MODEL") or meta.get("model")
        if not model or model != meta.get("model"):
            raise ValueError("Use the original replay model")
        baseline, cached_exposure = (read_final_baseline(a.baseline_final, digest, model, rows)
                                     if a.baseline_final is not None else (None, []))
        print(json.dumps({"arm": a.arm, "cases": len(rows), "period": [meta["start"], meta["end"]],
                          "channels": dict(Counter(r["channel"] for r in rows)),
                          "model": model, "prompt_sha": prompt_hash, "schema_sha": SCHEMA_SHA,
                          "baseline_cases": len(baseline) if baseline is not None else 0,
                          "cached_exposure": len(cached_exposure)}, indent=2))
        if a.dry_run:
            return 0
        if a.report and not a.db.is_file() and not a.attach_exposure:
            p.error("Run replay first")
        db = open_output(a.db, digest, model, prompt_hash)
        try:
            if baseline is not None:
                with db:
                    db.executemany("INSERT OR REPLACE INTO exposure VALUES (?,?,?)", cached_exposure)
            if a.attach_exposure:
                attach_exposure(db, rows)
            if not a.report:
                asyncio.run(run(db, rows, model, a.concurrency, a.limit, a.retry_errors, prompt))
            report(db, rows, meta, a.db, baseline, a.arm)
        finally:
            db.close()
    except (ValueError, OSError, sqlite3.Error) as exc:
        p.error(str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
