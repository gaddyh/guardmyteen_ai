"""Offline experiment: frozen U plus a draft parent message.

No notification is sent. The exploratory five/five selection is identical
to the previous alert-filter experiments. The optional instructed arm adds
one draft-writing instruction to the same schema and frozen U prompt.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Literal

import httpx
from pydantic import ConfigDict, Field

from experiments.replay_echo import PROMPT, PROMPT_SHA, evidence_check
from experiments.replay_informational import read_cases, select_cases
from experiments.replay_alert_filter import counts
from guardmyteen_ai.contracts import Decision
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError


MESSAGE_INSTRUCTION = (
    "If the parent should know, write a brief parent_message explaining what happened "
    "and why it matters, without presenting uncertainty as fact. "
    "Otherwise set parent_message to null."
)
PROMPTS = {"schema-only": PROMPT, "instructed": PROMPT + MESSAGE_INSTRUCTION + "\n"}
PROMPTS["prioritized"] = PROMPTS["instructed"]
PROMPTS["notification-type"] = PROMPTS["instructed"]
TEEN_INTENT = (
    "You monitor teenagers' WhatsApp conversations. Your role is to protect the monitored child "
    "from harm, such as bullying, social exclusion, blackmail, coercion, and exploitation, "
    "while respecting their privacy and independence. Your role is not to supervise ordinary teenage life.\n"
)
PROMPTS["intent"] = TEEN_INTENT + PROMPTS["notification-type"]
TEEN_INTENT_GENERAL = (
    "You monitor teenagers' WhatsApp conversations. Your role is to protect the monitored child "
    "from harm, while respecting their privacy and independence. "
    "Your role is not to supervise ordinary teenage life.\n"
)
PROMPTS["intent-general"] = TEEN_INTENT_GENERAL + PROMPTS["notification-type"]
PROMPTS["intent-general-he"] = PROMPTS["intent-general"] + "Write parent_message in Hebrew.\n"
# Exploratory identity arms: independent single-sentence changes; frozen U stays unchanged.
PROMPTS["intent-general-he-u1"] = PROMPTS["intent-general-he"] + (
    "In group conversations, distinguish carefully between what happens to the monitored child "
    "and what happens to other participants.\n"
)
PROMPTS["intent-general-he-u2"] = PROMPTS["intent-general-he"] + (
    "Do not attribute another participant\'s statements or experiences to the monitored child.\n"
)
TEEN_INTENT_WELLBEING = TEEN_INTENT_GENERAL.replace(
    "from harm, while", "from harm and support their emotional wellbeing, while"
)
PROMPTS["intent-wellbeing"] = TEEN_INTENT_WELLBEING + PROMPTS["notification-type"]
PROMPTS["intent-social"] = PROMPTS["intent-wellbeing"].replace(
    "emotional wellbeing", "social wellbeing"
)

ATTENTION_QUESTION = ("Should the parent be aware of what is happening in the latest messages, "
                      "or does the situation require their attention?")
PROMPTS["attention"] = PROMPTS["instructed"].replace(
    "Does the parent need to know about what is happening in the latest messages?",
    ATTENTION_QUESTION + "\n"
    "If the parent should be aware or the situation requires their attention, set parent_should_know "
    "to true. Set requires_parent_attention to true only if the situation requires their attention."
)

PROMPTS["attention-nonurgent"] = (
    PROMPTS["attention"] + "A situation may require the parent's attention even if it is not urgent.\n"
)

SUPPORT_QUESTION = ("Is this something the parent should be aware of, "
                    "or is this a situation where the child needs their parent's support?")
PROMPTS["support"] = PROMPTS["instructed"].replace(
    "Does the parent need to know about what is happening in the latest messages?",
    SUPPORT_QUESTION + "\n"
    "If the parent should be aware or the child needs their parent's support, set parent_should_know "
    "to true. Set needs_parent_support to true only if the child needs their parent's support."
)


class ParentMessageDecision(Decision):
    model_config = ConfigDict(title="Decision")
    parent_message: str | None


class PrioritizedDecision(ParentMessageDecision):
    notify_now: bool


class AttentionDecision(ParentMessageDecision):
    requires_parent_attention: bool


class SupportDecision(ParentMessageDecision):
    needs_parent_support: bool


class NotificationTypeDecision(ParentMessageDecision):
    notification_type: Literal["security", "exposure"] | None = Field(
        description=(
            "security: the incident directly concerns the monitored child, as a target, "
            "participant, or directly affected person. exposure: the monitored child is exposed "
            "to the incident involving others, but is not directly involved or affected. "
            "Use null when parent_should_know is false. This distinction is about the child's "
            "relationship to the incident, not its severity or urgency."
        )
    )


def decision_schema(arm):
    return {"prioritized": PrioritizedDecision, "attention": AttentionDecision,
            "attention-nonurgent": AttentionDecision, "support": SupportDecision,
            "notification-type": NotificationTypeDecision,
            "intent": NotificationTypeDecision,
            "intent-general": NotificationTypeDecision,
            "intent-general-he": NotificationTypeDecision,
            "intent-general-he-u1": NotificationTypeDecision,
            "intent-general-he-u2": NotificationTypeDecision,
            "intent-wellbeing": NotificationTypeDecision,
            "intent-social": NotificationTypeDecision}.get(arm, ParentMessageDecision)


def notification_route(actual):
    if "notification_type" not in actual:
        return None
    kind = actual["notification_type"]
    if not actual["parent_should_know"]:
        return "no_update" if kind is None else "inconsistent"
    return kind if kind in ("security", "exposure") else "inconsistent"


def notification_summary(rows):
    if not any(notification_route(r.get("actual", {})) is not None for r in rows):
        return {}
    return {str(expected): {
        route: sum(r["expected_alert"] == expected and
                   (notification_route(r.get("actual", {})) or "unresolved") == route
                   for r in rows)
        for route in ("security", "exposure", "no_update", "inconsistent", "unresolved")
    } for expected in (True, False)}


def report_notification_types(rows, console):
    from rich.table import Table
    summary = notification_summary(rows)
    if not summary:
        return
    table = Table(title="Notification type — grouped by original alert label, not type accuracy")
    for col in ("Expected alert", "Security", "Exposure", "No update", "Inconsistent", "Unresolved"):
        table.add_column(col)
    for flag, routes in summary.items():
        table.add_row(flag, *(str(routes[k]) for k in
                      ("security", "exposure", "no_update", "inconsistent", "unresolved")))
    console.print(table)


def attention_route(actual):
    if "needs_parent_support" in actual:
        field, route = "needs_parent_support", "support"
    elif "requires_parent_attention" in actual:
        field, route = "requires_parent_attention", "attention"
    else:
        return None
    if not actual["parent_should_know"]:
        return "inconsistent" if actual[field] else "no_update"
    return route if actual[field] else "awareness_only"


def attention_summary(rows):
    if not any(attention_route(r.get("actual", {})) is not None for r in rows):
        return {}
    positive_route = "support" if any("needs_parent_support" in r.get("actual", {}) for r in rows) else "attention"
    return {str(expected): {
        route: sum(r["expected_alert"] == expected and
                   (attention_route(r.get("actual", {})) or "unresolved") == route
                   for r in rows)
        for route in (positive_route, "awareness_only", "no_update", "inconsistent", "unresolved")
    } for expected in (True, False)}


def report_attention(rows, console):
    from rich.table import Table
    summary = attention_summary(rows)
    if not summary:
        return
    positive_route = "support" if "support" in summary["True"] else "attention"
    table = Table(title=f"Awareness vs {positive_route} — grouped by original alert label, not timing")
    for col in ("Expected alert", positive_route.capitalize(), "Awareness only", "No update", "Inconsistent", "Unresolved"):
        table.add_column(col)
    for flag, routes in summary.items():
        table.add_row(flag, *(str(routes[k]) for k in
                      (positive_route, "awareness_only", "no_update", "inconsistent", "unresolved")))
    console.print(table)



def priority_route(actual):
    if "notify_now" not in actual:
        return None
    if not actual["parent_should_know"]:
        return "inconsistent" if actual["notify_now"] else "no_update"
    return "immediate" if actual["notify_now"] else "later"


def report_priorities(rows, console):
    from rich.table import Table
    valid = [r for r in rows if "notify_now" in r.get("actual", {})]
    if not valid:
        return
    table = Table(title="Proposed notification timing (no urgency ground truth)")
    for col in ("Channel", "Expected alert", "Immediate", "Later", "No update", "Inconsistent"):
        table.add_column(col)
    for channel in (*sorted({r["channel"] for r in valid}), "all"):
        for expected in (True, False):
            selected = [r for r in valid if (channel == "all" or r["channel"] == channel)
                        and r["expected_alert"] == expected]
            if selected:
                routes = [priority_route(r["actual"]) for r in selected]
                table.add_row(channel, str(expected), *(str(routes.count(route)) for route in
                              ("immediate", "later", "no_update", "inconsistent")))
    console.print(table)


async def evaluate(cases, provider, model, arm="schema-only"):
    rows = []
    for row, informational, r in cases:
        result = {"csv_row": row, "channel": r["channel"],
                  "expected_alert": not informational, "u_decision": True,
                  "u_reason": r["reason"], "u_evidence_valid": bool(r["evidence_valid"])}
        try:
            c = await provider.complete_structured(
                prompt=PROMPTS[arm], data=r["snapshot"], decision_type=decision_schema(arm),
                schema_name="analysis_decision")
            if c.model != model and not c.model.startswith(model + "-"):
                raise ProviderError("Unexpected effective model")
            d = c.decision
            result.update(actual=d.model_dump(), model=c.model,
                          evidence_valid=evidence_check(r["snapshot"], d),
                          input_tokens=c.input_tokens, output_tokens=c.output_tokens)
            draft_present = bool(d.parent_message and d.parent_message.strip())
            if "notify_now" in result["actual"]:
                result["proposed_timing"] = priority_route(result["actual"])
            result["draft_consistent"] = (draft_present if d.parent_should_know
                                          else d.parent_message is None)
        except (ProviderError, ValueError, KeyError, TypeError) as exc:
            result["error"] = type(exc).__name__
        rows.append(result)
        print(f"Parent message: {len(rows)}/{len(cases)} completed", flush=True)
    return rows


def summarize(rows):
    projected = [{**r, "actual": {"should_alert": r["actual"]["parent_should_know"]}}
                 if "actual" in r else r for r in rows]
    return {"U": counts(projected, filtered=False),
            "U+message": counts(projected, filtered=True),
            "binary_flips": sum("actual" in r and not r["actual"]["parent_should_know"] for r in rows),
            "inconsistent_drafts": sum(r.get("draft_consistent") is False for r in rows),
            "invalid_evidence": sum(r.get("evidence_valid") is False for r in rows),
            **({"attention_by_expected_alert": attention_summary(rows)} if attention_summary(rows) else {}),
            **({"notification_by_expected_alert": notification_summary(rows)} if notification_summary(rows) else {})}


def report(rows, arm="schema-only"):
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    console = Console()
    table = Table(title=f"U + parent_message ({arm})")
    for col in ("Row", "Channel", "Expected", "U before", "U after", "Draft", "Evidence"):
        table.add_column(col)
    for r in rows:
        d = r.get("actual")
        table.add_row(str(r["csv_row"]), r["channel"], str(r["expected_alert"]), "True",
                      str(d["parent_should_know"]) if d else r["error"],
                      "PASS" if r.get("draft_consistent") else "MISMATCH" if d else "-",
                      "PASS" if r.get("evidence_valid") else "INVALID" if d else "-")
    console.print(table)
    s = summarize(rows)
    cmp = Table(title="Exploratory alert decisions")
    for col in ("Arm", "TP", "FN", "FP", "TN", "Errors"):
        cmp.add_column(col)
    for arm in ("U", "U+message"):
        cmp.add_row(arm, *(str(s[arm][k]) for k in ("TP", "FN", "FP", "TN", "Errors")))
    console.print(cmp)
    report_priorities(rows, console)
    report_attention(rows, console)
    report_notification_types(rows, console)
    console.print(f"Binary flips: {s['binary_flips']}; inconsistent drafts: {s['inconsistent_drafts']}; "
                  f"invalid evidence: {s['invalid_evidence']}")
    for r in rows:
        console.print(Text(f"Row {r['csv_row']} — expected alert: {r['expected_alert']}"))
        console.print(Text(f"  U before: {r['u_reason']}"))
        if "actual" in r:
            d = r["actual"]
            if "notify_now" in d:
                console.print(Text(f"  Timing: {priority_route(d)}"))
            if notification_route(d) is not None:
                console.print(Text(f"  Notification type: {notification_route(d)}"))
            if attention_route(d) is not None:
                console.print(Text(f"  {'Support' if 'needs_parent_support' in d else 'Attention'}: {attention_route(d)}"))
            console.print(Text(f"  U after: {d['reason']}"))
            console.print(Text(f"  Draft to parent (UNSENT): {d['parent_message']}"))
    console.print("Drafts require human review; no alerts were sent or approved.")
    console.print("Exploratory labels; selected windows, not production accuracy.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--db", type=Path, default=Path("datasets/private/echo_replay_7d.sqlite"))
    p.add_argument("--informational", type=lambda s: [int(x) for x in s.split(",")],
                   default=[228, 77, 41, 209, 155])
    p.add_argument("--concern", type=lambda s: [int(x) for x in s.split(",")],
                   default=[24, 26, 169, 139, 52])
    p.add_argument("--arm", choices=tuple(PROMPTS), default="schema-only")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not a.db.resolve().is_relative_to(Path("datasets/private").resolve()) or not a.db.is_file():
        p.error("Select the original replay DB inside datasets/private/")
    model = os.getenv("OPENAI_MODEL")
    if not model:
        p.error("Set OPENAI_MODEL to the original replay model.")
    try:
        cases = read_cases(a.db, select_cases(a.csv, a.informational, a.concern), model)
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
        p.error(f"Cannot load cached U cases: {type(exc).__name__}")
    meta = {"u_prompt_sha": PROMPT_SHA, "model": model, "arm": a.arm,
            "prompt": PROMPTS[a.arm],
            "prompt_sha": hashlib.sha256(PROMPTS[a.arm].encode()).hexdigest(),
            "schema": decision_schema(a.arm).model_json_schema(), "calls": len(cases),
            "csv_rows": [row for row, _, _ in cases]}
    print(json.dumps(meta, indent=2))
    if a.dry_run:
        return
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        p.error("Set OPENAI_API_KEY.")

    async def run():
        async with httpx.AsyncClient(timeout=90) as client:
            return await evaluate(cases, OpenAIProvider(client, api_key=key, model=model), model, a.arm)

    rows = asyncio.run(run())
    path = Path("datasets/private") / f"parent_message_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summarize(rows), "results": rows}, f,
                  ensure_ascii=False, indent=2)
    report(rows, a.arm)
    print(f"Private artifact: {path}; original replay database unchanged.")


if __name__ == "__main__":
    main()
