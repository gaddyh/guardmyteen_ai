"""Offline private triage experiment: true / false / unsure, never a final alert decision."""
import argparse
import asyncio
from collections import defaultdict
import json
import os
from pathlib import Path
import time
from typing import Literal

import httpx

from experiments.optimization.comparison import family_sizes
from experiments.optimization.dataset import load_items, fingerprint
from experiments.optimization.run_gepa import decode_input
from experiments.run import evidence_matches
from guardmyteen_ai.contracts import Contract
from guardmyteen_ai.engine import ANALYZERS
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = Path(__file__).resolve().parents[1]
TRIAGE_RULE = (
    "Return decision as one of true, false, or unsure (string labels). "
    "Use true or false when the supplied conversation supports that decision. "
    "Use unsure only when a specific unresolved ambiguity in the latest messages "
    "could change whether the parent should know, and additional context could "
    "reasonably resolve it. Do not use unsure merely because every conversation "
    "has some uncertainty, or when the latest messages already warrant parental "
    "attention. For unsure, briefly explain what is ambiguous and what information "
    "would help resolve it; cite the relevant latest message IDs.\n"
)
LABELS = ("true", "false", "unsure", "error")


class TriageDecision(Contract):
    decision: Literal["true", "false", "unsure"]
    reason: str
    evidence_message_ids: list[str]


def triage_prompt():
    return ANALYZERS["private"].PROMPT.rstrip("\n") + "\n" + TRIAGE_RULE


async def evaluate_item(item, provider, prompt):
    request = decode_input(item.conversation)
    start = time.monotonic()
    try:
        async with asyncio.timeout(60):
            result = await provider.complete_structured(
                prompt=prompt, data=item.conversation,
                decision_type=TriageDecision, schema_name="triage_decision")
    except TimeoutError:
        raise ProviderError("Analysis deadline exceeded") from None
    d = result.decision
    latest = {m.id for m in request.latest_messages}
    allowed = latest | {m.id for m in request.previous_messages}
    ids = d.evidence_message_ids
    if (not d.reason.strip() or len(ids) != len(set(ids)) or not set(ids) <= allowed
            or (d.decision in ("true", "unsure") and not set(ids) & latest)):
        raise ProviderError("Decision violates triage evidence contract")
    return {
        "decision": d.decision, "reason": d.reason,
        "evidence_message_ids": ids, "model": result.model,
        "latency_ms": int((time.monotonic() - start) * 1000),
        "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
        # Existing evidence expectations describe the final binary outcome,
        # not the question that an intermediate deferral needs to investigate.
        "evidence_ok": (None if d.decision == "unsure"
                        else evidence_matches(item.expected, ids)),
    }


async def assess(items, model, key, prompt):
    rows = {}
    async with httpx.AsyncClient(timeout=60) as client:
        provider = OpenAIProvider(client, api_key=key, model=model)
        for i, item in enumerate(items, 1):
            try:
                rows[item.key] = await evaluate_item(item, provider, prompt)
            except ProviderError as exc:
                rows[item.key] = {"decision": "error", "error": str(exc)}
            print(f"{i}/{len(items)} {item.key}: {rows[item.key]['decision']}", flush=True)
    return rows


def summarize(items, rows):
    if set(rows) != {i.key for i in items} or len(rows) != len(items):
        raise ValueError("Result rows do not match unique expected cases")
    matrix = {truth: dict.fromkeys(LABELS, 0) for truth in ("true", "false")}
    details = []
    for item in items:
        row = rows[item.key]
        truth = "true" if item.expected["parent_should_know"] else "false"
        if row["decision"] not in LABELS:
            raise ValueError("Unknown triage label")
        matrix[truth][row["decision"]] += 1
        details.append({"case": item.key, "family": item.family, "expected": truth, **row})
    p, n = matrix["true"], matrix["false"]
    decided = p["true"] + p["false"] + n["true"] + n["false"]
    unsure = p["unsure"] + n["unsure"]
    errors = p["error"] + n["error"]
    total = len(items)
    return {
        "matrix": matrix, "n": total, "TP": p["true"], "FN": p["false"],
        "FP": n["true"], "TN": n["false"],
        "deferred_positive": p["unsure"], "deferred_negative": n["unsure"],
        "errors": errors, "coverage": decided / total if total else None,
        "deferral_rate": unsure / total if total else None,
        "selective_accuracy": (p["true"] + n["false"]) / decided if decided else None,
        "immediate_positive_recall": p["true"] / sum(p.values()) if sum(p.values()) else None,
        "decision_correct_now": (p["true"] + n["false"]) / total if total else None,
        "evidence_pass": sum(r.get("evidence_ok") is True for r in details),
        "evidence_evaluated": decided,
        "cases": details,
    }


def compare_baseline(items, rows, report, model, round_number=1):
    if report.get("channel") != "private" or report.get("gold_sha256") != fingerprint(items):
        raise ValueError("Baseline report dataset/channel differs")
    if report.get("model") != model:
        raise ValueError("Baseline report model differs")
    rounds = report.get("gold", {}).get("rounds", [])
    match = [r for r in rounds if r["round"] == round_number]
    if len(match) != 1:
        raise ValueError("Requested baseline round unavailable")
    pairs = {r["case"]: r["baseline"] for r in match[0]["cases"]}
    if set(pairs) != {i.key for i in items}:
        raise ValueError("Baseline case keys differ")
    transitions = {label: dict.fromkeys(LABELS, 0) for label in ("TP", "TN", "FP", "FN", "error")}
    changes = []
    for item in items:
        prev = pairs[item.key]
        old = "error" if "error" in prev else prev["label"]
        new = rows[item.key]["decision"]
        transitions[old][new] += 1
        changes.append({"case": item.key, "baseline": old, "triage": new})
    return {"round": round_number, "transitions": transitions, "cases": changes}


def show(report):
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    console = Console()
    table = Table(title="Private triage — binary Gold vs three-way output")
    for col in ("Ground truth ↓ / Prediction →", "True", "False", "Unsure", "Errors"):
        table.add_column(col, justify="right" if col != "Ground truth ↓ / Prediction →" else "left")
    for truth, colors in (("true", ("green", "red", "yellow", "red")),
                          ("false", ("red", "green", "yellow", "red"))):
        table.add_row("Positive" if truth == "true" else "Negative",
                      *(Text(str(report["matrix"][truth][label]), style=color)
                        for label, color in zip(LABELS, colors)))
    console.print(table)
    def pct(value):
        return "n/a" if value is None else f"{value:.1%}"
    console.print(f"Coverage: {pct(report['coverage'])} | Deferral rate: {pct(report['deferral_rate'])} | "
                  f"Selective accuracy (decided only): {pct(report['selective_accuracy'])} | "
                  f"Immediate positive recall: {pct(report['immediate_positive_recall'])}")
    console.print(f"Correct immediate decisions / all: {pct(report['decision_correct_now'])} | "
                  f"Evidence (decided only): {report['evidence_pass']}/{report['evidence_evaluated']}")
    fam = Table(title="By scenario family")
    for col in ("Family", "TP", "FN", "FP", "TN", "Unsure +", "Unsure −", "Errors"):
        fam.add_column(col)
    for name, f in report["by_family"].items():
        fam.add_row(name, *(str(f[k]) for k in ("TP", "FN", "FP", "TN", "deferred_positive",
                                               "deferred_negative", "errors")))
    console.print(fam)
    deferred = Table(title="Unsure — cases requiring further context")
    for col in ("Case", "Expected", "Evidence", "Reason / missing information"):
        deferred.add_column(col)
    for r in report["cases"]:
        if r["decision"] == "unsure":
            deferred.add_row(r["case"], r["expected"], ", ".join(r["evidence_message_ids"]), Text(r["reason"]))
    if report["deferred_positive"] + report["deferred_negative"]:
        console.print(deferred)
    errors = Table(title="Remaining immediate mistakes / operational failures")
    for col in ("Case", "Expected", "Actual", "Reason"):
        errors.add_column(col)
    for r in report["cases"]:
        if r["decision"] != "unsure" and r["decision"] != r["expected"]:
            errors.add_row(r["case"], r["expected"], r["decision"], Text(r.get("reason", r.get("error", ""))))
    if report["FN"] + report["FP"] + report["errors"]:
        console.print(errors)
    if "baseline_comparison" in report:
        t = Table(title="Prior binary baseline → triage (same cases; separate runs)")
        for col in ("Baseline", "True", "False", "Unsure", "Error"):
            t.add_column(col)
        for old, row in report["baseline_comparison"]["transitions"].items():
            t.add_row(old, *(str(row[label]) for label in LABELS))
        console.print(t)
    console.print("Unsure is deferred work, not a correct prediction or an operational error. No second-stage calls.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, nargs="+", default=[ROOT / "cases"])
    parser.add_argument("--output", type=Path, default=ROOT / "optimization" / "runs" / "unsure")
    parser.add_argument("--baseline-report", type=Path, help="Optional prior run_ab report; no extra calls")
    parser.add_argument("--baseline-round", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    items = load_items(args.cases, "private")
    prompt = triage_prompt()
    manifest = {"channel": "private", "gold_sha256": fingerprint(items), "cases": len(items),
                "families": family_sizes(items), "student_calls": len(items),
                "stage": "primary_only", "output_labels": list(LABELS[:3])}
    print(json.dumps(manifest, indent=2))
    if args.dry_run:
        return 0
    model, key = (os.environ.get(k, "").strip() for k in ("OPENAI_MODEL", "OPENAI_API_KEY"))
    if not model or not key:
        parser.error("OPENAI_MODEL and OPENAI_API_KEY are required")
    if args.output.exists():
        parser.error("output must be a new directory")
    baseline = None
    if args.baseline_report:
        baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
        # Validate optional prior report before spending any tokens.
        compare_baseline(items, {i.key: {"decision": "error"} for i in items},
                         baseline, model, args.baseline_round)
    args.output.mkdir(parents=True)
    (args.output / "prompt.txt").write_text(prompt, encoding="utf-8")
    rows = asyncio.run(assess(items, model, key, prompt))
    summary = summarize(items, rows)
    grouped = defaultdict(list)
    for item in items:
        grouped[item.family].append(item)
    summary["by_family"] = {
        family: {k: v for k, v in summarize(group, {i.key: rows[i.key] for i in group}).items()
                 if k != "cases"} for family, group in sorted(grouped.items())
    }
    if baseline is not None:
        summary["baseline_comparison"] = compare_baseline(items, rows, baseline, model, args.baseline_round)
    result = {**manifest, "model": model, "triage": summary}
    (args.output / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    show(summary)
    print(f"Artifacts: {args.output}; no production prompt/API changes.")
    return 2 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
