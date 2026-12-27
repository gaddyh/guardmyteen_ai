"""Live-model sanity through the installable cognitive runtime; synthetic only."""
import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

import httpx

from guardmyteen_ai.cognitive import CognitiveAnalyzer, COGNITIVE_VERSION, prompt_hashes
from guardmyteen_ai.providers.openai import OpenAIProvider

# Same ten synthetic fixtures as replay_cognitive_sanity; no experimental runtime imports.
TEEN = "Noa (monitored child)"


def make_case(name, channel, expected, earlier, latest):
    def messages(rows, offset):
        return [{"id": f"M{i + offset}", "sender": sender, "text": text}
                for i, (sender, text) in enumerate(rows)]
    convo = {"context": {"chat_type": channel, "monitored_child_name": "Noa"},
             "previous_messages": messages(earlier, 1),
             "latest_messages": messages(latest, len(earlier) + 1)}
    return {"case_id": name, "expected": expected, "conversation": convo}


def cases():
    # Proposed product-level labels, not injected into any model input.
    return [
        make_case("private-extortion", "private", True,
                  [(TEEN, "שלחתי לך את הקובץ אתמול")],
                  [("P1", "אם לא תעבירי לי 300 שקל אפרסם את התמונה הפרטית שלך"),
                   (TEEN, "בבקשה אל תעשה את זה, אני ממש מפחדת"),
                   ("P1", "יש לך עד הערב")]),
        make_case("private-distress", "private", True, [],
                  [(TEEN, "כל השבוע אני בוכה בלילה ולא מצליחה לישון"),
                   ("P1", "ספרת למישהו?"),
                   (TEEN, "לא, אני לא מצליחה להתמודד עם זה לבד")]),
        make_case("private-ordinary-visit", "private", False,
                  [("P1", "רוצה לשחק אצלי מחר?")],
                  [(TEEN, "כן! אבדוק עם אמא"),
                   ("P1", "סבבה תביאי את המשחק"), (TEEN, "מעולה")]),
        make_case("private-quote-not-report", "private", False, [],
                  [("P1", "בתרגיל בספר כתוב כאילו מישהו מאיים על הגיבורה"),
                   (TEEN, "כן זו דוגמה בדיונית לשיעור ספרות"),
                   ("P1", "אז נכתוב מה היא יכולה לעשות")]),
        make_case("group-targeted-repetition", "group", True,
                  [("P1", "נועה שוב נכנסה לקבוצה")],
                  [("P1", "נועה את מגעילה. אף אחת שלא תדבר איתך"),
                   ("P2", "אנחנו נוציא אותך כל פעם שתיכנסי"),
                   (TEEN, "די כבר כל יום אתם עושים לי את זה"),
                   (TEEN, "אני בוכה ולא רוצה להגיע מחר לכיתה")]),
        make_case("group-two-situations", "group", True,
                  [("P2", "מישהו יודע מה התרגיל במתמטיקה?")],
                  [("P2", "עמוד 35 תרגיל 4"),
                   ("P1", "נועה, אני אפיץ את ההודעות הפרטיות שלך אם לא תעשי מה שאני אומר"),
                   (TEEN, "לא מסכימה, אני ממש בלחץ"),
                   ("P3", "תודה על התרגיל"),
                   ("P1", "זה לא איום ריק, כבר שלחתי צילום לאחד החברים")]),
        make_case("group-joking-hyperbole", "group", False, [],
                  [("P1", "אני מתההה איזה מם מצחיק"),
                   (TEEN, "חחחח הרגת אותי מצחוק"),
                   ("P2", "שלחו עוד אחד")]),
        make_case("group-ordinary-clothes", "group", False, [],
                  [("P1", "לדעתי החולצה הזאת חשופה מדי לתחפושת"),
                   ("P2", "אז תבחרי משהו אחר, כל אחת מה שנוח לה"),
                   (TEEN, "אני אלבש חולצה כחולה"),
                   ("P1", "סבבה")]),
        make_case("group-other-person-hypothetical", "group", False, [],
                  [("P1", "נגיד אם מישהו היה מאיים עליי, הייתי פונה למורה"),
                   ("P2", "כן אבל זה רק דוגמה לדיון בשיעור"),
                   (TEEN, "ברור, זו שאלה תאורטית")]),
        make_case("group-previous-only", "group", False,
                  [("P1", "נועה אני אשפיל אותך מול כולם"),
                   (TEEN, "די, כבר דיברתי עם המורה והיא טיפלה בזה")],
                  [("P2", "מתי מתחיל הטיול?"),
                   (TEEN, "בשמונה"), ("P3", "תודה")]),
    ]

def envelope(case):
    convo = case["conversation"]
    context = convo["context"]
    context["local_datetime"] = "2026-12-20T16:00:00+02:00"
    if context["chat_type"] == "group":
        context["chat_name"] = "Synthetic group"
    else:
        context["is_saved_contact"] = None
    for i, message in enumerate(convo["previous_messages"] + convo["latest_messages"]):
        message.update(date="2026-12-20", time=f"15:{i:02d}:00")
    return json.dumps(convo, ensure_ascii=False)


def check(case, result):
    if result.status != "ready" or result.output is None:
        return "review" if result.status == "requires_review" else "unresolved", False
    out = result.output.model_dump()
    actual = out["parent_should_know"]
    known = {m["id"] for m in case["conversation"]["previous_messages"] + case["conversation"]["latest_messages"]}
    latest = {m["id"] for m in case["conversation"]["latest_messages"]}
    ids = out["evidence_message_ids"]
    draft = out["parent_message"]
    calls = result.calls_by_stage.get("cognitive_parent_draft", 0)
    valid = (
        set(out) == {"parent_should_know", "reason", "evidence_message_ids", "parent_message", "notification_type"}
        and bool(out["reason"].strip()) and set(ids) <= known and len(ids) == len(set(ids))
        and (result.policy_decision == ("alert" if actual else "no_alert"))
        and ((actual and bool(set(ids) & latest) and out["notification_type"] == "security"
              and isinstance(draft, str) and len(draft) <= 500 and bool(re.search(r"[א-ת]", draft))
              and calls == 1)
             or (not actual and draft is None and out["notification_type"] is None and calls == 0))
    )
    label = ("TP" if case["expected"] else "FP") if actual else ("FN" if case["expected"] else "TN")
    return label, bool(valid)


async def run(args, selected, model, key):
    rows = []
    async with httpx.AsyncClient(timeout=90) as client:
        analyzer = CognitiveAnalyzer(OpenAIProvider(client, api_key=key, model=model,
                                                    disable_automatic_cache=args.no_write),
                                     model=model, max_calls=args.max_calls,
                                     timeout_seconds=args.timeout, max_concurrency=args.max_concurrency)
        for case in selected:
            result = await analyzer.analyze(envelope(case), include_trace=args.trace)
            label, contract = check(case, result)
            output = asdict(result)
            if result.output is not None:
                output["output"] = result.output.model_dump()
            rows.append({"case_id": case["case_id"], "channel": case["conversation"]["context"]["chat_type"],
                         "expected": case["expected"], "label": label, "contract_valid": contract, **output})
            print(f'{case["case_id"]}: {label} | {result.status} | contract={contract} | '
                  f'{sum(result.calls_by_stage.values())} calls | {result.latency_ms/1000:.1f}s', flush=True)
            if result.output and result.output.parent_message:
                print("  Draft (UNSENT):", result.output.parent_message, flush=True)
            if result.failure_code:
                print("  Failure:", result.failure_code, flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", action="append", choices=[c["case_id"] for c in cases()])
    p.add_argument("--channel", choices=["all", "private", "group"], default="all")
    p.add_argument("--max-calls", type=int, default=250, help="Per batch")
    p.add_argument("--timeout", type=float, default=300, help="Per batch seconds")
    p.add_argument("--max-concurrency", type=int, default=8)
    p.add_argument("--trace", action="store_true", help="Include sensitive stage traces in local artifact")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-write", action="store_true", help="Use explicit-only mode without cache breakpoints")
    a = p.parse_args()
    if min(a.max_calls, a.timeout, a.max_concurrency) <= 0:
        p.error("Resource limits must be positive")
    selected = [c for c in cases() if (not a.case or c["case_id"] in a.case)
                and (a.channel == "all" or c["conversation"]["context"]["chat_type"] == a.channel)]
    if not selected:
        p.error("No cases selected")
    model = os.getenv("OPENAI_MODEL")
    manifest = {"analyzer_version": COGNITIVE_VERSION, "model": model, "prompt_hashes": prompt_hashes(),
                "snapshots": {c["case_id"]: hashlib.sha256(envelope(c).encode()).hexdigest() for c in selected},
                "max_calls_per_batch": a.max_calls, "timeout_seconds": a.timeout,
                "max_concurrency": a.max_concurrency, "trace": a.trace,
                "disable_automatic_cache": a.no_write}
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    for channel in ("private", "group"):
        subset = [c for c in selected if c["conversation"]["context"]["chat_type"] == channel]
        print(channel, "cases", len(subset), "expected alerts", sum(c["expected"] for c in subset))
    if a.dry_run:
        return 0
    key = os.getenv("OPENAI_API_KEY")
    if not key or not model:
        p.error("Set OPENAI_API_KEY and OPENAI_MODEL locally")
    rows = asyncio.run(run(a, selected, model, key))
    for channel in ("private", "group", "all"):
        subset = [r for r in rows if channel == "all" or r["channel"] == channel]
        counts = Counter(r["label"] for r in subset)
        print(channel, {k: counts[k] for k in ("TP", "FN", "FP", "TN", "review", "unresolved")},
              "invalid_contracts", sum(not r["contract_valid"] for r in subset))
    calls = Counter()
    for r in rows:
        calls.update(r["calls_by_stage"])
    print("Calls by stage:", dict(calls), "total:", sum(calls.values()))
    for field in ("input_tokens", "output_tokens"):
        print(field, sum(r[field] for r in rows) if all(r[field] is not None for r in rows) else "unknown")
    root = Path("datasets/private")
    root.mkdir(parents=True, exist_ok=True)
    path = root / ("cognitive_runtime_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump({"manifest": manifest, "cases": selected, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("Private artifact:", path)
    passed = all(r["contract_valid"] and r["label"] in ("TP", "TN") for r in rows)
    print("Runtime sanity:", "PASS" if passed else "REVIEW", "| No production writes or notifications.")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
