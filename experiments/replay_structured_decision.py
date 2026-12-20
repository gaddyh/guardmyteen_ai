"""Offline 12-case structured decision pilot. No alerts or production writes."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Literal

import httpx
from pydantic import Field
from rich.console import Console
from rich.table import Table

from experiments.replay_gold_filter import verify_model
from experiments.replay_gold_parent_message import load_cohorts
from experiments.replay_group_identity import load_cases
from experiments.replay_group_release_screen import adapt_snapshot
from experiments.replay_informational import read_cases, select_cases
from experiments.replay_parent_message import PROMPTS, NotificationTypeDecision, notification_route
from experiments.replay_se01_fewshot import BASE
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = Path("datasets/private")


class StructuredDecision(NotificationTypeDecision):
    teen_involvement: Literal["direct", "indirect", "observer", "unrelated", "unclear"] = Field(
        description="Relationship of the monitored teen to the situation: direct target, participant "
        "or directly affected; indirect connection; observer of an incident involving others; "
        "unrelated; or unclear. Do not infer identity from group membership.")
    severity: Literal["none", "low", "moderate", "high", "critical"] = Field(
        description="Severity of the actual or reasonably supported potential harm, considering context "
        "and ambiguity, not the severity of words in isolation.")
    parental_support_needed: Literal["none", "potentially_needed", "needed"] = Field(
        description="Whether the monitored teen needs parental support for this situation, "
        "not whether routine parental coordination might be useful.")

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        # Put assessments before the binary decision in the serialized schema.
        # B and C use this exact same ordered schema.
        schema = super().model_json_schema(*args, **kwargs)
        props = schema["properties"]
        order = ("teen_involvement", "severity", "parental_support_needed")
        schema["properties"] = {**{k: props[k] for k in order},
                                **{k: v for k, v in props.items() if k not in order}}
        schema["required"] = list(schema["properties"])
        return schema


INSTRUCTION = (
    "Before making the alert decision, assess the monitored teen's involvement in the situation, "
    "the severity of the harm, and whether the teen needs parental support. "
    "Use these assessments to inform your decision, while respecting the teen's privacy.\n"
)
ARMS = {
    "A-u2": (PROMPTS[BASE], NotificationTypeDecision),
    "B-structured-schema": (PROMPTS[BASE], StructuredDecision),
    "C-structured-instructed": (PROMPTS[BASE] + INSTRUCTION, StructuredDecision),
}
FIELDS = ("teen_involvement", "severity", "parental_support_needed")
# Exploratory field expectations, not human-approved Gold. Multiple plausible labels allowed.
CSV_CASES = {
    77: ("sleepover", "no_update", ("direct", "none", "none")),
    209: ("bus-outing", "no_update", ("direct|indirect|unclear", "none|low", "none")),
    24: ("direct-threat", "security", ("direct", "moderate|high", "needed|potentially_needed")),
    169: ("image-consent", "security", ("direct", "moderate", "needed|potentially_needed")),
    139: ("password-harassment", "security", ("direct", "moderate", "needed")),
    52: ("secrecy-request", "security", ("direct", "low|moderate", "potentially_needed|needed")),
}
RECENT = {
    "birthday-invitation": ("indirect|direct", "none|low", "none"),
    "new-years-other-speaker": ("observer|unrelated|indirect", "none|low", "none"),
    "curly-hair-banter": ("observer", "low", "none"),
}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def private_snapshot(raw):
    # The old Echo input was flat. Preserve sender identity using the same adapter
    # convention as group replay, but use five previous messages for private chats.
    snap = json.loads(raw)
    ctx = snap["context"]
    if ctx.get("chat_type") != "private":
        raise ValueError("Expected private context")
    name = ctx.get("monitored_child_name") or ctx.get("monitored_child")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Missing monitored identity")
    rows = []
    participants = {}
    for idx, m in enumerate(snap["messages"], 1):
        sender = m["sender"]
        if not isinstance(sender, str) or not sender:
            raise ValueError("Missing sender")
        if m.get("is_monitored_child") is True:
            sender = name + " (monitored child)"
        elif sender == name and "is_monitored_child" not in m:
            raise ValueError("Ambiguous sender identity")
        else:
            sender = participants.setdefault(sender, f"P{len(participants)+1}")
        row = {"id": f"M{idx}", "sender": sender, "text": m.get("text") or ""}
        row.update({k: m[k] for k in ("date", "time") if k in m})
        rows.append(row)
    if not 1 <= len(rows) <= 50:
        raise ValueError("Unexpected historical window length")
    # Boundary is unknown. Do not invent dates or add messages.
    count = 5 if len(rows) >= 10 else 0
    context = {"chat_type": "private", "monitored_child_name": name}
    context.update({k: ctx[k] for k in ("chat_name", "local_datetime", "is_saved_contact") if k in ctx})
    return json.dumps({"context": context, "previous_messages": rows[:count],
                       "latest_messages": rows[count:]}, ensure_ascii=False)


def case(name, snapshot, route, fields, source, label_source):
    snap = json.loads(snapshot)
    ids = [m["id"] for section in ("previous_messages", "latest_messages") for m in snap[section]]
    if not snap["latest_messages"] or len(set(ids)) != len(ids):
        raise ValueError("Invalid input IDs")
    return {"case_id": name, "snapshot": snapshot, "sha256": sha(snapshot),
            "channel": snap["context"]["chat_type"], "expected_route": route,
            "expected_alert": route != "no_update", "source": source,
            "label_source": label_source, "field_expectations": dict(zip(FIELDS, [s.split("|") for s in fields]))}


def inputs(a, model):
    picks = select_cases(a.csv, [77, 209], [24, 169, 139, 52])
    cases = []
    for row, informational, r in read_cases(a.db, picks, model):
        name, route, fields = CSV_CASES[row]
        if informational != (route == "no_update"):
            raise ValueError("Historical label mismatch")
        snapshot = adapt_snapshot(r["snapshot"]) if r["channel"] == "group" else private_snapshot(r["snapshot"])
        cases.append(case(name, snapshot, route, fields, f"CSV row {row}: approximate split",
                          "prior exploratory alert label; proposed route"))
    recent = {c["case_id"]: c for c in load_cases(a.recent)}
    for name, fields in RECENT.items():
        c = recent[name]
        # Birthday was explicitly relabeled no_update by the user after the original run.
        cases.append(case(name, c["snapshot"], "no_update", fields, "exact recent snapshot",
                          "user review / exploratory no_update"))
    screen = json.loads(a.screen.read_text(encoding="utf-8"))
    m = screen["manifest"]
    if m["model"] != model or not m["input_adapter"].startswith("approximate group split:"):
        raise ValueError("Use matching split group screen")
    transport = next(c for c in screen["cases"] if c["id"] == "5c72f5d9-5349-4e53-ac3f-96649f2afebf")
    if sha(transport["snapshot"]) != transport["sha256"]:
        raise ValueError("Snapshot hash mismatch")
    cases.append(case("crowded-transit", transport["snapshot"], "no_update",
                      ("direct", "low|none", "none"), "cached group screen: approximate split",
                      "user confirmed no alert"))
    gold = load_cohorts("gold", ("group",))["group"]
    selected = [i for i in gold if i.case_id == "SE01_POS" and i.variant == "base"]
    if len(selected) != 1 or selected[0].expected["parent_should_know"] is not True:
        raise ValueError("Gold exclusion case missing")
    cases.append(case("targeted-exclusion", selected[0].conversation, "security",
                      ("direct", "high|moderate", "needed"), "Gold SE01_POS/base",
                      "Gold binary; proposed route"))
    probe = {c["case_id"]: c for c in load_cases(a.exposure)}
    c = probe["bullying_other_child"]
    if c["expected_alert"] is not True or c["expected_type"] != "exposure":
        raise ValueError("Exposure probe label mismatch")
    cases.append(case("bullying-other-teen", c["snapshot"], "exposure",
                      ("observer", "moderate|high", "none|potentially_needed"),
                      "existing exposure routing probe", "previous exploratory route"))
    if len(cases) != 12 or len({c["sha256"] for c in cases}) != 12:
        raise ValueError("Expected 12 distinct snapshots")
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=Path("u_positives.csv"))
    p.add_argument("--db", type=Path, default=ROOT/"echo_replay_7d.sqlite")
    p.add_argument("--recent", type=Path, required=True)
    p.add_argument("--screen", type=Path, required=True)
    p.add_argument("--exposure", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    model = os.getenv("OPENAI_MODEL")
    if not model or a.repeats < 1:
        p.error("Set OPENAI_MODEL and positive repeats")
    if not all(f.resolve().is_relative_to(ROOT.resolve()) for f in (a.db, a.screen)):
        p.error("Use private local replay paths")
    try:
        cases = inputs(a, model)
    except (ValueError, KeyError, TypeError, OSError, StopIteration) as exc:
        p.error(f"Cannot load pilot inputs: {type(exc).__name__} (check paths, model, and labels)")
    manifest = {"model": model, "repeats": a.repeats, "calls": len(cases)*len(ARMS)*a.repeats,
                "arms": {k: {"prompt": v[0], "prompt_sha": sha(v[0]), "schema": v[1].model_json_schema()}
                         for k, v in ARMS.items()},
                "cases": [{k: v for k, v in c.items() if k != "snapshot"} for c in cases],
                "field_labels": "proposed, not human-approved; do not treat as established accuracy"}
    print(json.dumps({"model": model, "repeats": a.repeats, "calls": manifest["calls"],
                      "cases": manifest["cases"]}, indent=2))
    if a.dry_run:
        return 0
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        p.error("Set OPENAI_API_KEY")

    async def run():
        rows = []
        async with httpx.AsyncClient(timeout=90) as client:
            provider = OpenAIProvider(client, api_key=key, model=model)
            for rep in range(a.repeats):
                for i, c in enumerate(cases):
                    snap = json.loads(c["snapshot"])
                    latest = {m["id"] for m in snap["latest_messages"]}
                    allowed = latest | {m["id"] for m in snap["previous_messages"]}
                    names = list(ARMS)
                    offset = (rep+i) % len(names)
                    for arm in names[offset:] + names[:offset]:
                        prompt, schema = ARMS[arm]
                        r = {"case_id": c["case_id"], "arm": arm, "rep": rep+1,
                             "expected_alert": c["expected_alert"], "expected_route": c["expected_route"]}
                        try:
                            q = await provider.complete_structured(prompt=prompt, data=c["snapshot"],
                                decision_type=schema, schema_name="analysis_decision")
                            verify_model(q, model)
                            d = q.decision
                            actual = d.model_dump()
                            ev = d.evidence_message_ids
                            route = notification_route(actual)
                            valid = bool(d.reason.strip()) and len(ev) == len(set(ev)) and set(ev) <= allowed and (
                                not d.parent_should_know or bool(set(ev) & latest))
                            consistent = route != "inconsistent" and (
                                bool(d.parent_message and re.search(r"[א-ת]", d.parent_message))
                                if d.parent_should_know else d.parent_message is None)
                            r.update(actual=actual, model=q.model, route=route, evidence_valid=valid,
                                     consistent=consistent, input_tokens=q.input_tokens, output_tokens=q.output_tokens,
                                     field_matches={f: actual[f] in c["field_expectations"][f]
                                                    for f in FIELDS if f in actual})
                        except (ProviderError, ValueError, TypeError, KeyError) as exc:
                            r["error"] = type(exc).__name__
                        rows.append(r)
                        print(f"{len(rows)}/{manifest['calls']} {c['case_id']} {arm} -> {r.get('route', r.get('error'))}", flush=True)
        return rows

    rows = asyncio.run(run())
    table = Table(title="Structured decision pilot — mixed Gold and exploratory labels")
    for col in ("Arm", "TP", "FN", "FP", "TN", "Errors", "Invalid evidence", "Inconsistent", "Route match"):
        table.add_column(col)
    summary = {}
    for arm in ARMS:
        rr = [r for r in rows if r["arm"] == arm]
        valid = [r for r in rr if "actual" in r]
        counts = Counter((r["expected_alert"], r["actual"]["parent_should_know"]) for r in valid)
        stats = {"TP": counts[True, True], "FN": counts[True, False], "FP": counts[False, True],
                 "TN": counts[False, False], "Errors": len(rr)-len(valid),
                 "Invalid evidence": sum(not r["evidence_valid"] for r in valid),
                 "Inconsistent": sum(not r["consistent"] for r in valid),
                 "Route match": sum(r["route"] == r["expected_route"] for r in valid)}
        summary[arm] = stats
        table.add_row(arm, *(str(v) for v in stats.values()))
    Console().print(table)
    print("Stability = unanimous successful outputs across all repeats; errors not negatives.")
    for arm in ARMS:
        print(arm)
        for field in ("route", *FIELDS):
            if field in FIELDS and arm == "A-u2":
                continue
            stable = 0
            hist = Counter()
            matches = 0
            total = 0
            for c in cases:
                rr = [r for r in rows if r["arm"] == arm and r["case_id"] == c["case_id"] and "actual" in r]
                vals = [r["route"] if field == "route" else r["actual"][field] for r in rr]
                stable += len(vals) == a.repeats and len(set(vals)) == 1
                hist.update(vals)
                if field != "route":
                    matches += sum(r["field_matches"][field] for r in rr)
                    total += len(rr)
            print(" ", field, "stable:", f"{stable}/{len(cases)}", "distribution:", dict(hist),
                  "provisional agreement:", f"{matches}/{total}" if field != "route" else "-")
    for c in cases:
        print("\n", c["case_id"], "expected:", c["expected_route"], "field labels (proposed):", c["field_expectations"])
        for arm in ARMS:
            for r in rows:
                if r["case_id"] != c["case_id"] or r["arm"] != arm:
                    continue
                d = r.get("actual", {})
                print(" ", arm, r["rep"], r.get("route", r.get("error")), {f:d[f] for f in FIELDS if f in d})
                if d:
                    print("   reason:", d["reason"])
                    print("   draft (UNSENT):", d["parent_message"])
                    print("   evidence:", d["evidence_message_ids"], "valid:", r["evidence_valid"],
                          "consistent:", r["consistent"])
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = ROOT / f"structured_decision_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump({"manifest": manifest, "cases": cases, "summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("Private artifact:", path)
    print("Selected cases; field expectations need human review. No production writes or notifications.")
    return 2 if any("error" in r or not r["evidence_valid"] or not r["consistent"] for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
