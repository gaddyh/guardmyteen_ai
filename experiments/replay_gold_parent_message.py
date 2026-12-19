"""Compare instructed U + draft against a matching saved Gold U run."""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import httpx

from experiments.optimization.dataset import fingerprint, load_items
from experiments.optimization.metric import score_decision
from experiments.replay_echo import PROMPT_SHA
from experiments.replay_gold_filter import verify_model
from experiments.replay_parent_message import (PROMPTS, decision_schema, priority_route,
                                               report_priorities, report_attention, attention_summary, attention_route,
                                               report_notification_types, notification_summary, notification_route)
from experiments.replay_alert_filter import counts
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = Path(__file__).resolve().parent


def match_baseline(report, items, model):
    manifest = report["manifest"]
    if (manifest["dataset"] != "gold" or manifest["repeats"] != 1
            or manifest["u_prompt_sha"] != PROMPT_SHA or report["model"] != model):
        raise ValueError("Baseline dataset, repeats, model or U prompt mismatch")
    for channel, group in items.items():
        if manifest["channels"][channel]["sha256"] != fingerprint(group):
            raise ValueError(f"Baseline fingerprint mismatch: {channel}")
    rows = {(r["channel"], r["case"]): r for r in report["rows"]}
    if len(rows) != len(report["rows"]):
        raise ValueError("Duplicate baseline rows")
    for channel, group in items.items():
        for item in group:
            r = rows[channel, item.key]
            if r["expected_alert"] != item.expected["parent_should_know"]:
                raise ValueError("Baseline label mismatch")
            if "u_error" in r or type(r.get("u_decision")) is not bool:
                raise ValueError("Baseline contains an unresolved U error")
    return rows


async def evaluate(items, baseline, provider, model, arm="instructed"):
    rows = []
    for channel, group in items.items():
        for item in group:
            old = baseline[channel, item.key]
            r = {"channel": channel, "case": item.key, "family": item.family,
                 "expected_alert": item.expected["parent_should_know"],
                 "u_decision": old["u_decision"], "u_reason": old["u"]["reason"]}
            try:
                c = await provider.complete_structured(
                    prompt=PROMPTS[arm], data=item.conversation,
                    decision_type=decision_schema(arm), schema_name="analysis_decision")
                verify_model(c, model)
                d = c.decision
                actual = d.model_dump()
                _, evidence, _ = score_decision(item.expected, actual)
                snap = json.loads(item.conversation)
                allowed = {m["id"] for section in ("previous_messages", "latest_messages")
                           for m in snap[section]}
                ids = d.evidence_message_ids
                r.update(actual=actual, model=c.model, input_tokens=c.input_tokens,
                         output_tokens=c.output_tokens, evidence_match=evidence,
                         evidence_valid=(bool(d.reason.strip()) and len(ids) == len(set(ids))
                                         and set(ids) <= allowed and
                                         (not d.parent_should_know or bool(ids))),
                         draft_consistent=bool(d.parent_message and d.parent_message.strip())
                         if d.parent_should_know else d.parent_message is None)
                if "notify_now" in actual:
                    r["proposed_timing"] = priority_route(actual)
            except (ProviderError, ValueError, KeyError, TypeError) as exc:
                r["error"] = type(exc).__name__
            rows.append(r)
            print(f"{len(rows)} {channel} {item.key}", flush=True)
    return rows


def summarize(rows):
    projected = [{**r, "actual": {"should_alert": r["actual"]["parent_should_know"]}}
                 if "actual" in r else r for r in rows]
    valid = [r for r in rows if "actual" in r]
    return {"U": counts(projected, filtered=False),
            "U+message": counts(projected, filtered=True),
            "flips": sum(r["u_decision"] != r["actual"]["parent_should_know"] for r in valid),
            "new_FN": sum(r["expected_alert"] and r["u_decision"] and
                          not r["actual"]["parent_should_know"] for r in valid),
            "invalid_evidence": sum(r.get("evidence_valid") is False for r in valid),
            "draft_inconsistency": sum(r.get("draft_consistent") is False for r in valid),
            **({"attention_by_expected_alert": attention_summary(rows)} if attention_summary(rows) else {}),
            **({"notification_by_expected_alert": notification_summary(rows)} if notification_summary(rows) else {})}


def report(rows):
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text
    console = Console()
    table = Table(title="Gold — cached frozen U vs U+parent_message")
    for col in ("Channel", "Arm", "TP", "FN", "FP", "TN", "Errors", "Flips", "New FN"):
        table.add_column(col)
    subsets = {c: [r for r in rows if r["channel"] == c]
               for c in sorted({r["channel"] for r in rows})}
    subsets["all"] = rows
    summary = {ch: summarize(rs) for ch, rs in subsets.items()}
    for ch, s in summary.items():
        for arm in ("U", "U+message"):
            table.add_row(ch, arm, *(str(s[arm][k]) for k in ("TP", "FN", "FP", "TN", "Errors")),
                          str(s["flips"]) if arm != "U" else "-",
                          str(s["new_FN"]) if arm != "U" else "-")
    console.print(table)
    report_priorities(rows, console)
    report_attention(rows, console)
    report_notification_types(rows, console)
    for r in rows:
        d = r.get("actual")
        if d is None:
            console.print(Text(f"{r['channel']} {r['case']}: {r['error']}"))
        elif d["parent_should_know"] or r["u_decision"] != d["parent_should_know"]:
            console.print(Text(f"{r['channel']} {r['case']} — expected={r['expected_alert']}, "
                               f"U={r['u_decision']}, new={d['parent_should_know']}"))
            if "notify_now" in d:
                console.print(Text(f"  Timing: {priority_route(d)}"))
            if notification_route(d) is not None:
                console.print(Text(f"  Notification type: {notification_route(d)}"))
            if attention_route(d) is not None:
                console.print(Text(f"  {'Support' if 'needs_parent_support' in d else 'Attention'}: {attention_route(d)}"))
            console.print(Text(f"  Reason: {d['reason']}"))
            console.print(Text(f"  Draft (UNSENT): {d['parent_message']}"))
    console.print("Draft inconsistency and invalid evidence are scored separately.")
    console.print("Separate model runs, correlated Gold variants; no deployment or notification.")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True, help="Saved replay_gold_filter Gold report.json")
    p.add_argument("--channel", choices=("all", "private", "group"), default="all")
    p.add_argument("--arm", choices=tuple(PROMPTS), default="instructed")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    model = os.getenv("OPENAI_MODEL")
    if not model:
        p.error("Set OPENAI_MODEL to the original U model")
    channels = ("private", "group") if a.channel == "all" else (a.channel,)
    items = {ch: load_items([ROOT / "cases" / ch], ch) for ch in channels}
    try:
        baseline = match_baseline(json.loads(a.baseline.read_text(encoding="utf-8")), items, model)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        p.error(f"Cannot match baseline: {exc if isinstance(exc, ValueError) else type(exc).__name__}")
    meta = {"dataset": "gold", "source": "gold_parent_message", "model": model,
            "arm": a.arm, "baseline": str(a.baseline), "u_prompt_sha": PROMPT_SHA,
            "prompt_sha": hashlib.sha256(PROMPTS[a.arm].encode()).hexdigest(),
            "schema": decision_schema(a.arm).model_json_schema(),
            "channels": {ch: {"cases": len(group), "sha256": fingerprint(group)}
                         for ch, group in items.items()},
            "calls": sum(map(len, items.values()))}
    print(json.dumps(meta, indent=2))
    if a.dry_run:
        return 0
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        p.error("Set OPENAI_API_KEY")

    async def run():
        async with httpx.AsyncClient(timeout=90) as client:
            provider = OpenAIProvider(client, api_key=key, model=model)
            return await evaluate(items, baseline, provider, model, a.arm)

    rows = asyncio.run(run())
    summary = report(rows)
    path = ROOT / "optimization" / "runs" / f"parent_message_gold_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"
    path.mkdir(parents=True, exist_ok=False)
    (path / "report.json").write_text(json.dumps({"meta": meta, "summary": summary, "rows": rows},
                                               ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Local artifact: {path / 'report.json'}")
    return 2 if summary["all"]["U+message"]["Errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
