"""Paired, offline Gold replay of the frozen cognitive pipeline vs production-policy U."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import httpx
from rich.console import Console
from rich.table import Table

from experiments import replay_cognitive_sanity as pipeline
from experiments.replay_gold_parent_message import load_cohorts
from experiments.optimization.dataset import fingerprint
from experiments.replay_parent_message import PROMPTS, decision_schema
from experiments.replay_gold_filter import verify_model
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

FROZEN_COMMIT = "aa66fb061a0756e5aef9f6fc900cfa52fa059963"
U_ARM = "intent-general-he-u2"
U_PROMPTS = {
    "private": PROMPTS[U_ARM],
    "group": PROMPTS[U_ARM] + "Exposure to inappropriate content does not necessarily warrant notifying the parent.\n",
}
U_HASHES = {
    "private": "5cfd6a6150c27c9e08270970dec4d2b6626d7bc1835729baaabb75336a48f3df",
    "group": "2fba529885abf2e62c7c34875b52f7f4e8193823a7ce29ba2bd30943039bad4f",
}
U_SCHEMA_SHA = "11eb22462a71a844678ace383fde7ea9eb92e4c8992cb192f50d4bbf7117df2b"
ROOT = Path("datasets/private")


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def verify_frozen():
    # Do not silently test a different implementation, prompt, fixture or dependency.
    root = Path(__file__).resolve().parent.parent
    check = subprocess.run(
        ["git", "diff", "--exit-code", FROZEN_COMMIT, "--", ".", ":(exclude)experiments/replay_cognitive_gold.py"],
        cwd=root, capture_output=True, text=True)
    if check.returncode:
        raise ValueError("Tracked files differ from frozen commit (or commit is unavailable). "
                         "Use the clean replay commit in a separate worktree.")
    if {k: digest(v) for k, v in U_PROMPTS.items()} != U_HASHES:
        raise ValueError("U prompt differs from the production PR #212 reference.")
    schema = decision_schema(U_ARM).model_json_schema()
    if digest(json.dumps(schema, sort_keys=True, ensure_ascii=False)) != U_SCHEMA_SHA:
        raise ValueError("U schema differs from the production reference; check installed dependencies.")


def gold_cases(items):
    cases = []
    for ch, group in items.items():
        for i in group:
            expected = i.expected["parent_should_know"]
            if type(expected) is not bool:
                raise ValueError("Non-binary Gold label")
            convo = json.loads(i.conversation)
            cid = ch + "/" + i.key
            cases.append({"case_id": cid, "channel": ch, "family": i.family,
                          "expected": expected, "conversation": convo, "snapshot": i.conversation})
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate case/variant")
    return cases


def validate_u(d, convo):
    evidence = d["evidence_message_ids"]
    latest = {m["id"] for m in convo["latest_messages"]}
    all_ids = latest | {m["id"] for m in convo["previous_messages"]}
    if not d["reason"].strip() or len(evidence) != len(set(evidence)) or not set(evidence) <= all_ids:
        return False
    if d["parent_should_know"]:
        return bool(set(evidence) & latest and d["notification_type"] in ("security", "exposure")
                    and re.search(r"[\u0590-\u05FF]", d["parent_message"] or ""))
    return d["notification_type"] is None and d["parent_message"] is None


async def evaluate_u(provider, model, case):
    attempts = []
    for _ in range(2):
        try:
            q = await provider.complete_structured(
                prompt=U_PROMPTS[case["channel"]], data=case["snapshot"],
                decision_type=decision_schema(U_ARM), schema_name="analysis_decision")
            verify_model(q, model)
            d = q.decision.model_dump()
            valid = validate_u(d, case["conversation"])
            attempts.append({"actual": d, "valid": valid, "model": q.model,
                             "input_tokens": q.input_tokens, "output_tokens": q.output_tokens})
            if valid:
                return {"decision": "alert" if d["parent_should_know"] else "no_alert",
                        "actual": d, "attempts": attempts}
        except (ProviderError, ValueError, KeyError, TypeError) as exc:
            attempts.append({"error": type(exc).__name__})
    return {"decision": "unresolved", "attempts": attempts}


def outcome(expected, actual):
    if actual == "alert":
        return "TP" if expected else "FP"
    if actual == "no_alert":
        return "FN" if expected else "TN"
    return actual


def summarize(rows, channels):
    table = Table(title="Paired Gold — cognitive v1 vs production-policy U (binary Gold)")
    keys = ("TP", "FN", "FP", "TN", "review", "unresolved")
    for col in ("Channel", "Arm", *keys, "Review+", "Unresolved+"):
        table.add_column(col)
    summary = {}
    for ch in (*channels, "all"):
        subset = [r for r in rows if ch == "all" or r["channel"] == ch]
        summary[ch] = {}
        for arm in ("u", "cognitive"):
            counts = Counter(outcome(r["expected"], r[arm]["decision"]) for r in subset)
            rp = sum(r["expected"] and r[arm]["decision"] == "review" for r in subset)
            up = sum(r["expected"] and r[arm]["decision"] == "unresolved" for r in subset)
            summary[ch][arm] = {**{k: counts[k] for k in keys},
                                "review_positive": rp, "unresolved_positive": up}
            table.add_row(ch, arm, *(str(counts[k]) for k in keys), str(rp), str(up))
    Console().print(table)
    print("Review+ / Unresolved+ are subsets with positive Gold labels; they are NOT counted as detected.")
    print("Candidate partial-alert rows:", sum(r["cognitive"]["decision"] == "alert" and
                                             bool(r["cognitive"]["issues"]) for r in rows))
    for r in rows:
        u, c = r["u"]["decision"], r["cognitive"]["decision"]
        expected = "alert" if r["expected"] else "no_alert"
        if u != c or c != expected or r["cognitive"]["issues"]:
            print("\n", r["case_id"], "| expected:", expected, "| U:", u, "| cognitive:", c)
            print(" U:", r["u"].get("actual", {}).get("reason", "unresolved"))
            for unit in r["cognitive"]["units"]:
                print("  Situation:", unit["unit"]["situation"]["description"])
                for h in unit["harms"]:
                    print("   Harm:", h["harm"]["description"], "|",
                          pipeline.base.value(h["severity"]), pipeline.base.value(h["likelihood"]),
                          "=>", h["policy"])
            for issue in r["cognitive"]["issues"]:
                print("  ISSUE:", issue)
    print("Gold variants are correlated; this is not production accuracy or release approval.")
    print("Binary labels only. Candidate does not generate parent drafts or exposure/security routes.")
    return summary


def save(path, data, create=False):
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        if create and path.exists():
            raise FileExistsError(path)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channel", choices=("all", "private", "group"), default="all")
    p.add_argument("--max-calls", type=int, default=2500)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", type=Path, help="Resume an incomplete private artifact")
    a = p.parse_args()
    model = os.getenv("OPENAI_MODEL")
    if not model or a.max_calls < 1:
        p.error("Set OPENAI_MODEL and use a positive call budget")
    channels = ("private", "group") if a.channel == "all" else (a.channel,)
    try:
        verify_frozen()
        items = load_cohorts("gold", channels)
        cases = gold_cases(items)
        manifest = {**pipeline.manifest(model, cases, 1, a.max_calls),
                    "frozen_commit": FROZEN_COMMIT, "u_prompt_hashes": U_HASHES,
                    "u_schema_hash": U_SCHEMA_SHA,
                    "dataset": "gold", "channels": {ch: {"count": len(items[ch]),
                    "fingerprint": fingerprint(items[ch])} for ch in channels}}
        ROOT.mkdir(parents=True, exist_ok=True)
        path = a.resume or ROOT / ("cognitive_gold_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
        if not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Artifact must remain under datasets/private")
        state = {"manifest": manifest, "rows": [], "calls": {}}
        if a.resume:
            state = json.loads(path.read_text(encoding="utf-8"))
            if state["manifest"] != manifest:
                raise ValueError("Resume manifest differs (including call budget)")
            prefix = [c["case_id"] for c in cases[:len(state["rows"])]]
            if [r["case_id"] for r in state["rows"]] != prefix:
                raise ValueError("Resume cases not a valid prefix of this Gold cohort")
            # If an earlier run hit budget, do not carry unresolved budget failures into the comparison.
            if sum(state["calls"].values()) >= a.max_calls:
                raise ValueError("Call budget exhausted; start a new run with a larger budget.")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("Cases:", len(cases), "completed:", len(state["rows"]), "call budget:", a.max_calls)
    if a.dry_run:
        return 0
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        p.error("Set OPENAI_API_KEY locally")

    async def run():
        async with httpx.AsyncClient(timeout=90) as client:
            counted = pipeline.CountedProvider(OpenAIProvider(client, api_key=key, model=model), a.max_calls)
            counted.calls.update(state["calls"])
            for c in cases[len(state["rows"]):]:
                if sum(counted.calls.values()) >= a.max_calls:
                    break
                u = await evaluate_u(counted, model, c)
                candidate = await pipeline.evaluate(counted, model, c, 1)
                state["rows"].append({"case_id": c["case_id"], "channel": c["channel"],
                                      "family": c["family"], "expected": c["expected"],
                                      "u": u, "cognitive": candidate})
                state["calls"] = dict(counted.calls)
                save(path, state)
                print(f"{len(state['rows'])}/{len(cases)} {c['case_id']} | U={u['decision']} "
                      f"cognitive={candidate['decision']} | calls={sum(counted.calls.values())}", flush=True)
            return len(state["rows"]) == len(cases)

    if not a.resume:
        save(path, state, create=True)
    print("Checkpoint:", path, flush=True)
    complete = asyncio.run(run())
    state["complete"] = complete
    state["summary"] = summarize(state["rows"], channels)
    save(path, state)
    print("Attempted provider calls:", state["calls"])
    print("Private artifact:", path, "| Complete:", complete)
    print("Offline only — no notifications or deployment.")
    return 2 if not complete or any(r["u"]["decision"] == "unresolved"
                 or r["cognitive"]["issues"] for r in state["rows"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
