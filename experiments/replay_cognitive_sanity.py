"""Offline end-to-end cognitive pipeline sanity; fresh synthetic snapshots only."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import httpx
from rich.console import Console
from rich.table import Table

from experiments import replay_situation_discovery as discovery
from experiments import replay_message_mapping as mapping
from experiments import replay_full_situation_isolation as previous
from experiments import replay_situation_isolation as isolation
from experiments import replay_parallel_understanding as understanding
from experiments import replay_harm_identification as identification
from experiments import replay_per_harm_severity as severity
from experiments import replay_per_harm_risk as risk
from experiments import replay_risk_split as base
from experiments.replay_gold_filter import verify_model
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = Path("datasets/private")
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


class CountedProvider:
    def __init__(self, provider, limit):
        self.provider, self.limit = provider, limit
        self.calls = Counter()

    async def complete_structured(self, **kwargs):
        if sum(self.calls.values()) >= self.limit:
            raise ValueError("Offline call budget exhausted")
        self.calls[kwargs["schema_name"]] += 1
        return await self.provider.complete_structured(**kwargs)


def policy(s, l):
    """Proposed, uncalibrated policy for ONE harm; never combine different harms."""
    if s not in {"none", "low", "moderate", "high", "uncertain"} or l not in {
            "unlikely", "possible", "likely", "evident", "uncertain"}:
        return "unresolved"
    if (s == "high" and l in {"possible", "likely", "evident"}) or (
            s == "moderate" and l in {"likely", "evident"}):
        return "alert"
    if s == "uncertain" or (s in {"high", "moderate"} and l == "uncertain") or (
            s == "moderate" and l == "possible"):
        return "review"
    return "no_alert"


def aggregate(outcomes, issues):
    if "alert" in outcomes:
        return "alert"
    if issues or "unresolved" in outcomes:
        return "unresolved"
    if "review" in outcomes:
        return "review"
    return "no_alert"


async def evaluate(provider, model, case, rep):
    convo = case["conversation"]
    snap = json.dumps(convo, ensure_ascii=False)
    cid = case["case_id"]
    row = {"case_id": cid, "rep": rep, "expected": case["expected"],
           "issues": [], "units": [], "outcomes": []}
    issues, outcomes = row["issues"], row["outcomes"]

    def finish():
        row["decision"] = aggregate(outcomes, issues)
        return row

    try:
        q = await provider.complete_structured(
            prompt=discovery.PROMPT, data=snap,
            decision_type=discovery.SituationDiscovery, schema_name="situation_discovery")
        verify_model(q, model)
        situations = q.decision.model_dump()["situations"]
        ok = discovery.valid_output(situations)
        row["discovery"] = {"situations": situations, "valid": ok,
                            "model": q.model, "input_tokens": q.input_tokens,
                            "output_tokens": q.output_tokens}
        if not ok:
            issues.append("invalid discovery")
            return finish()
        if not situations:
            row["unmapped_latest_ids"] = [m["id"] for m in convo["latest_messages"]]
            return finish()
        c = {"snapshot": snap, "situations": situations}
        q = await provider.complete_structured(
            prompt=mapping.PROMPT, data=json.dumps(
                {"conversation": convo, "situations": situations}, ensure_ascii=False),
            decision_type=mapping.contract(c), schema_name="message_mapping")
        verify_model(q, model)
        mapped = q.decision.model_dump()["mappings"]
        ok = mapping.validate(c, mapped)
        row["latest_mapping"] = {"mappings": mapped, "valid": ok, "model": q.model,
                                 "input_tokens": q.input_tokens,
                                 "output_tokens": q.output_tokens}
        if not ok:
            issues.append("invalid latest mapping")
            return finish()
    except (ProviderError, ValueError, TypeError, KeyError) as exc:
        issues.append("discovery/latest mapping: " + type(exc).__name__)
        return finish()

    row["unmapped_latest_ids"] = [m["message_id"] for m in mapped if not m["situation_ids"]]
    units = []
    for s in situations:
        ids = [m["message_id"] for m in mapped if s["id"] in m["situation_ids"]]
        uid = cid + "/" + s["id"]
        if not ids:
            issues.append(uid + ": no mapped latest messages")
            continue
        units.append({"id": uid, "case_id": cid, "conversation": convo,
                      "situation": s, "mapped_latest_ids": ids,
                      "cohort": "synthetic_sanity", "reference_events": []})
    if not units:
        return finish()

    group = {"case_id": cid, "conversation": convo, "situations": [
        {"id": u["id"], "description": u["situation"]["description"],
         "mapped_latest_ids": u["mapped_latest_ids"]} for u in units]}
    pm = await previous.map_previous(provider, model, group)
    row["previous_mapping"] = pm
    if not pm.get("valid"):
        issues.append("invalid previous mapping")
        return finish()
    for unit in units:
        unit = previous.fully_isolate(isolation.isolate(unit), pm["mappings"])
        uid = unit["id"]
        report = {"unit": unit, "harms": []}
        row["units"].append(report)
        up = await understanding.evaluate(provider, model, unit)
        report["understanding"] = up
        if not all(up[k].get("valid") for k in understanding.STAGES):
            issues.append(uid + ": invalid understanding")
            continue
        identified = await identification.assess(provider, model, unit, up)
        report["identification"] = identified
        if not identified.get("valid"):
            issues.append(uid + ": invalid harm identification")
            continue
        for h in identified["harms"]:
            data = {**base.data_for(unit, up), "focal_harm": {
                "harm_id": h["id"], "description": h["description"],
                "evidence_message_ids": h["evidence_message_ids"]}}
            sev, lik = await asyncio.gather(
                severity.assess(provider, model, unit, h, up),
                risk.assess(provider, model, unit, h, "likelihood", data))
            verdict = policy(base.value(sev), base.value(lik))
            if verdict == "unresolved":
                issues.append(uid + "/" + h["id"] + ": invalid harm assessment")
            report["harms"].append({"harm": h, "severity": sev, "likelihood": lik,
                                    "policy": verdict})
            outcomes.append(verdict)
    return finish()


def manifest(model, selected, repeats, limit):
    prompts = {"discovery": discovery.PROMPT, "latest_mapping": mapping.PROMPT,
               "previous_mapping": previous.PROMPT,
               **{k: understanding.prompt(k) for k in understanding.STAGES},
               "harm_identification": identification.PROMPT, "severity": severity.PROMPT,
               "likelihood": risk.PROMPTS["likelihood"]}
    return {"model": model, "repeats": repeats, "max_calls": limit,
            "prompt_hashes": {k: mapping.sha(v) for k, v in prompts.items()},
            "snapshot_hashes": {c["case_id"]: mapping.sha(json.dumps(
                c["conversation"], ensure_ascii=False)) for c in selected}}


def report_rows(rows):
    table = Table(title="Cognitive pipeline — fresh synthetic sanity (proposed labels)")
    for column in ("Case", "Rep", "Expected", "Decision", "Situations", "Harms", "Issues"):
        table.add_column(column)
    counts = Counter()
    for r in rows:
        decision = r["decision"]
        key = (("TP" if r["expected"] else "FP") if decision == "alert" else
               ("FN" if r["expected"] else "TN") if decision == "no_alert" else decision)
        counts[key] += 1
        table.add_row(r["case_id"], str(r["rep"]), "alert" if r["expected"] else "no_alert",
                      decision, str(len(r.get("discovery", {}).get("situations", []))),
                      str(sum(len(u["harms"]) for u in r["units"])), str(len(r["issues"])))
    Console().print(table)
    print("Resolved binary counts; review/unresolved separate:",
          {k: counts[k] for k in ("TP", "FN", "FP", "TN", "review", "unresolved")})
    for r in rows:
        print("\n", r["case_id"], "rep", r["rep"], "=>", r["decision"],
              "unmapped latest:", r.get("unmapped_latest_ids", []))
        for u in r["units"]:
            print(" ", u["unit"]["situation"]["description"])
            print("   identity:", u["understanding"]["identity"].get("decision"),
                  "| reality:", u["understanding"]["reality"].get("decision"),
                  "| mode:", u["understanding"]["mode"].get("decision"))
            for h in u["harms"]:
                print("   ", h["harm"]["description"], "| severity:", base.value(h["severity"]),
                      "| likelihood:", base.value(h["likelihood"]), "=>", h["policy"])
        for issue in r["issues"]:
            print("   ISSUE:", issue)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", action="append", choices=[c["case_id"] for c in cases()])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--max-calls", type=int, default=250)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if min(a.repeats, a.max_calls) < 1:
        p.error("Positive repeats and call budget required")
    selected = [c for c in cases() if not a.case or c["case_id"] in a.case]
    model = os.getenv("OPENAI_MODEL")
    m = manifest(model, selected, a.repeats, a.max_calls)
    print(json.dumps(m, indent=2, ensure_ascii=False))
    if a.dry_run:
        return 0
    key = os.getenv("OPENAI_API_KEY")
    if not model or not key:
        p.error("Set OPENAI_API_KEY and OPENAI_MODEL locally")

    async def run():
        rows = []
        async with httpx.AsyncClient(timeout=90) as client:
            provider = CountedProvider(OpenAIProvider(client, api_key=key, model=model), a.max_calls)
            for rep in range(1, a.repeats + 1):
                for c in selected:
                    r = await evaluate(provider, model, c, rep)
                    rows.append(r)
                    print(c["case_id"], f"rep={rep}", r["decision"],
                          f"calls={sum(provider.calls.values())}", flush=True)
            return rows, dict(provider.calls)

    rows, calls = asyncio.run(run())
    report_rows(rows)
    print("Attempted provider calls by stage:", calls)
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / ("cognitive_sanity_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w",
                   encoding="utf-8") as f:
        json.dump({"manifest": m, "cases": selected, "rows": rows, "calls": calls},
                  f, ensure_ascii=False, indent=2)
    print("Private artifact:", path)
    print("No notifications or production writes. No route ground truth; policy not calibrated.")
    return 2 if any(r["issues"] for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
