"""Evaluate frozen U -> D/E on approved private/group Gold or private held-out.

U is called once per case/repetition. The filter sees only the original conversation
if U is positive. This is an offline comparison, not a deployment gate.
"""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import httpx
from experiments.optimization.dataset import check_heldout, fingerprint, load_items
from experiments.optimization.metric import score_decision
from experiments.replay_echo import PROMPT, PROMPT_SHA
from experiments.replay_alert_filter import (ARMS, counts, filter_input, filter_schema,
                                             normalize_filter_decision)
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = Path(__file__).resolve().parent


def verify_model(completion, model):
    if completion.model != model and not completion.model.startswith(model + "-"):
        raise ProviderError("Unexpected effective model")


async def evaluate(items_by_channel, provider, model, repeats=1, arm="D"):
    if arm not in ("D", "E"):
        raise ValueError("Unknown cascade filter")
    schema, schema_name = filter_schema(arm)
    rows = []
    total = sum(map(len, items_by_channel.values())) * repeats
    for repeat in range(1, repeats + 1):
        for channel, items in items_by_channel.items():
            for item in items:
                expected = item.expected["parent_should_know"]
                row = {"case": item.key, "family": item.family, "channel": channel,
                       "repeat": repeat, "expected_alert": expected, "filter_called": False}
                try:
                    u = await provider.complete(prompt=PROMPT, data=item.conversation)
                    verify_model(u, model)
                    d = u.decision.model_dump()
                    row.update(u=d, u_decision=d["parent_should_know"],
                               u_model=u.model, u_input_tokens=u.input_tokens,
                               u_output_tokens=u.output_tokens)
                    _, evidence, _ = score_decision(item.expected, d)
                    raw = json.loads(item.conversation)
                    allowed = {m["id"] for section in ("previous_messages", "latest_messages")
                               for m in raw[section]}
                    ids = d["evidence_message_ids"]
                    row["u_evidence_valid"] = (
                        bool(d["reason"].strip()) and len(ids) == len(set(ids))
                        and set(ids) <= allowed and (not d["parent_should_know"] or bool(ids)))
                    row["u_evidence_match"] = evidence
                except (ProviderError, ValueError, KeyError, TypeError) as exc:
                    row["u_error"] = type(exc).__name__
                else:
                    if not row["u_decision"]:
                        row["actual"] = {"should_alert": False, "reason": "U negative; filter skipped"}
                    else:
                        row["filter_called"] = True
                        try:
                            f = await provider.complete_structured(
                                prompt=ARMS[arm],
                                data=filter_input({"snapshot": item.conversation}, arm),
                                decision_type=schema, schema_name=schema_name)
                            verify_model(f, model)
                            row.update(actual=normalize_filter_decision(f.decision, arm), filter_model=f.model,
                                       filter_input_tokens=f.input_tokens,
                                       filter_output_tokens=f.output_tokens)
                        except (ProviderError, ValueError, KeyError, TypeError) as exc:
                            row["filter_error"] = type(exc).__name__
                rows.append(row)
                print(f"{len(rows)}/{total} {channel} {item.key}", flush=True)
    return rows


def summarize(rows, arm="D"):
    baseline = counts([r for r in rows if "u_error" not in r], filtered=False)
    baseline["Errors"] = sum("u_error" in r for r in rows)
    final = counts(rows, filtered=True)
    rejected = [r for r in rows if r.get("u_decision") is True and
                r.get("actual", {}).get("should_alert") is False]
    return {
        "U": baseline, f"U+{arm}": final,
        f"routed_to_{arm}": sum(r["filter_called"] for r in rows),
        "FP_removed": sum(not r["expected_alert"] for r in rejected),
        "TP_lost": sum(r["expected_alert"] for r in rejected),
        f"{arm}_errors": sum("filter_error" in r for r in rows),
        "U_evidence_invalid": sum(r.get("u_evidence_valid") is False for r in rows),
        "U_evidence_match": sum(r.get("u_evidence_match") is True for r in rows),
    }


def report(rows, arm="D"):
    from rich.console import Console
    from rich.table import Table
    console = Console()
    table = Table(title=f"Frozen U vs U+{arm} — decision performance")
    for col in ("Channel", "Arm", "TP", "FN", "FP", "TN", "Errors"):
        table.add_column(col)
    routing = Table(title="Filter effect (same U decisions)")
    for col in ("Channel", f"{arm} calls", "FP removed", "NEW FN", f"{arm} errors", "Invalid U evidence"):
        routing.add_column(col)
    subsets = {c: [r for r in rows if r["channel"] == c]
               for c in sorted({r["channel"] for r in rows})}
    subsets["all"] = rows
    summary = {}
    for channel, subset in subsets.items():
        s = summarize(subset, arm)
        summary[channel] = s
        for name in ("U", f"U+{arm}"):
            table.add_row(channel, name, *(str(s[name][k]) for k in ("TP", "FN", "FP", "TN", "Errors")))
        routing.add_row(channel, *(str(s[k]) for k in (f"routed_to_{arm}", "FP_removed", "TP_lost",
                                                      f"{arm}_errors", "U_evidence_invalid")))
    console.print(table)
    console.print(routing)
    families = Table(title="Filter effect by scenario family")
    for col in ("Channel / family", f"{arm} calls", "FP removed", "NEW FN", f"{arm} errors"):
        families.add_column(col)
    for channel, family in sorted({(r["channel"], r["family"]) for r in rows}):
        s = summarize([r for r in rows if (r["channel"], r["family"]) == (channel, family)], arm)
        families.add_row(f"{channel} / {family}", *(str(s[k]) for k in
                         (f"routed_to_{arm}", "FP_removed", "TP_lost", f"{arm}_errors")))
    console.print(families)
    for r in rows:
        u = r.get("u_decision")
        final = r.get("actual", {}).get("should_alert")
        if final == r["expected_alert"] and u == final:
            continue
        console.print(f"r{r['repeat']} {r['channel']} {r['case']}: "
                      f"expected={r['expected_alert']}, U={u}, final={final}", markup=False)
        console.print(f"  U: {r.get('u', {}).get('reason', r.get('u_error', ''))}", markup=False)
        console.print(f"  {arm}: {r.get('actual', {}).get('reason', r.get('filter_error', ''))}", markup=False)
    console.print("Evidence is scored separately on U; the filter has no evidence field.")
    console.print("Correlated Gold variants; not production accuracy or deployment approval.")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("gold", "heldout"), default="gold")
    p.add_argument("--channel", choices=("private", "group", "all"), default="all")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--arm", choices=("D", "E"), default="D")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.repeats < 1:
        p.error("repeats must be positive")
    if a.dataset == "heldout" and a.channel != "private":
        p.error("Use --channel private for approved held-out; group held-out not verified.")
    channels = ("private", "group") if a.channel == "all" else (a.channel,)
    items = {}
    for ch in channels:
        gold = load_items([ROOT / "cases" / ch], ch)
        if a.dataset == "heldout":
            selected = load_items([ROOT / "heldout" / ch], ch)
            check_heldout(gold, selected)
        else:
            selected = gold
        if len({i.key for i in selected}) != len(selected):
            p.error(f"Duplicate variant key in {ch}")
        items[ch] = selected
    n = sum(map(len, items.values())) * a.repeats
    manifest = {
        "dataset": a.dataset, "repeats": a.repeats, "u_prompt_sha": PROMPT_SHA,
        "filter_arm": a.arm,
        "filter_prompt_sha": hashlib.sha256(ARMS[a.arm].encode()).hexdigest(),
        "u_prompt": PROMPT, "filter_prompt": ARMS[a.arm],
        "filter_schema": filter_schema(a.arm)[0].model_json_schema(), "input": "Gold model-facing envelope",
        "channels": {ch: {"cases": len(group), "labels": dict(Counter(
            "positive" if i.expected["parent_should_know"] else "negative" for i in group)),
            "sha256": fingerprint(group)} for ch, group in items.items()},
        "U_calls": n, "filter_calls_max": n, "total_calls_max": n * 2,
    }
    if a.arm == "D":
        manifest.update(d_prompt=ARMS["D"], d_prompt_sha=manifest["filter_prompt_sha"], D_calls_max=n)
    print(json.dumps(manifest, indent=2))
    if a.dry_run:
        return 0
    model = os.getenv("OPENAI_MODEL")
    key = os.getenv("OPENAI_API_KEY")
    if not model or not key:
        p.error("Set OPENAI_MODEL and OPENAI_API_KEY")
    async def run():
        async with httpx.AsyncClient(timeout=90) as client:
            return await evaluate(items, OpenAIProvider(client, api_key=key, model=model), model, a.repeats, a.arm)
    rows = asyncio.run(run())
    summary = report(rows, a.arm)
    output = ROOT / "optimization" / "runs" / f"u{a.arm.lower()}_{a.dataset}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(
        {"manifest": manifest, "model": model, "summary": summary, "rows": rows},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Local artifact: {output / 'report.json'}; no production changes.")
    return 2 if summary["all"][f"U+{a.arm}"]["Errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
