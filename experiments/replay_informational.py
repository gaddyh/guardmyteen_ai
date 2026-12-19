"""Schema-only U replay experiment. All inputs/results stay local.

Usage: python -m experiments.replay_informational --csv u_positives.csv \
  --informational 228,77,41,209,155 --concern 24,26,169,139,52
The row numbers are 1-based data rows in the supplied CSV, excluding header.
Labels are exploratory expectations, not Gold or a production routing policy.
"""
import argparse
import asyncio
import csv
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import httpx
from pydantic import ConfigDict
from guardmyteen_ai.contracts import Decision
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError
from experiments.replay_echo import PROMPT, PROMPT_SHA, evidence_check


class InformationalDecision(Decision):
    model_config = ConfigDict(title="Decision")
    informational_only: bool


class ActionableDecision(Decision):
    model_config = ConfigDict(title="Decision")
    actionable_concern: bool


class SafetyDecision(Decision):
    model_config = ConfigDict(title="Decision")
    safety_concern: bool


class MeaningfulDecision(Decision):
    model_config = ConfigDict(title="Decision")
    meaningful_concern: bool


SCHEMAS = {
    "informational_only": InformationalDecision,
    "actionable_concern": ActionableDecision,
    "safety_concern": SafetyDecision,
    "meaningful_concern": MeaningfulDecision,
}


def expected_flag(field, informational):
    return informational if field == "informational_only" else not informational


def routes_to_concern(field, decision):
    flag = decision[field]
    return decision["parent_should_know"] and (
        not flag if field == "informational_only" else flag
    )


def select_cases(csv_path, informational, concern):
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    picks = [(i, True) for i in informational] + [(i, False) for i in concern]
    if not informational or not concern or len({i for i, _ in picks}) != len(picks):
        raise ValueError("Specify distinct, nonempty sets of data-row numbers.")
    if any(i < 1 or i > len(rows) for i, _ in picks):
        raise ValueError("CSV row number out of range.")
    return [(i, expected, rows[i - 1]["evaluation_id"]) for i, expected in picks]


def read_cases(db_path, picks, model):
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        meta = dict(db.execute("SELECT key,value FROM meta"))
        if meta.get("prompt_sha") != PROMPT_SHA or meta.get("model") != model:
            raise ValueError("Use the original frozen U replay database and model.")
        cases = []
        for row, expected, eid in picks:
            r = db.execute(
                """SELECT c.snapshot,c.channel,c.echo,r.decision,r.reason,r.evidence_valid,r.evidence
                FROM cases c JOIN results r USING(id)
                WHERE c.evaluation_id=? AND r.error IS NULL""", (eid,)
            ).fetchone()
            if r is None or r["decision"] != 1 or r["echo"] != 0:
                raise ValueError(f"CSV row {row} is not a completed Echo-False/U-True case.")
            cases.append((row, expected, dict(r)))
    return cases


async def run(cases, model, key, field):
    results = []
    async with httpx.AsyncClient(timeout=90) as client:
        provider = OpenAIProvider(client, api_key=key, model=model)
        for row, expected, r in cases:
            result = {
                "csv_row": row, "channel": r["channel"],
                "field": field, "expected_informational_only": expected,
                "expected_flag": expected_flag(field, expected),
                "baseline_decision": True, "baseline_reason": r["reason"],
                "baseline_evidence_valid": bool(r["evidence_valid"]),
            }
            try:
                c = await provider.complete_structured(
                    prompt=PROMPT, data=r["snapshot"],
                    decision_type=SCHEMAS[field], schema_name="analysis_decision",
                )
                if c.model != model and not c.model.startswith(model + "-"):
                    raise ProviderError("Unexpected effective model")
                d = c.decision
                result.update(actual=d.model_dump(), model=c.model,
                              evidence_valid=evidence_check(r["snapshot"], d),
                              input_tokens=c.input_tokens, output_tokens=c.output_tokens)
            except (ProviderError, ValueError, KeyError, TypeError) as exc:
                result["error"] = type(exc).__name__
            results.append(result)
            print(f"{field}: {len(results)}/{len(cases)} completed", flush=True)
    return results


def report(results, field):
    from rich.console import Console
    from rich.table import Table
    console = Console()
    table = Table(title=f"Frozen U + {field} (schema only)")
    for col in ("CSV row", "Channel", "U before", "U after", "Flag expected", "Flag actual", "Result", "Evidence"):
        table.add_column(col)
    counts = {(True, True): 0, (True, False): 0, (False, True): 0, (False, False): 0}
    changes = errors = 0
    for r in results:
        expected = r["expected_flag"]
        if "error" in r:
            errors += 1
            table.add_row(str(r["csv_row"]), r["channel"], "True", "-", str(expected), "-", r["error"], "-")
            continue
        d = r["actual"]
        info = d[field]
        decision = d["parent_should_know"]
        changes += not decision
        counts[(expected, info)] += 1
        table.add_row(str(r["csv_row"]), r["channel"], "True", str(decision), str(expected), str(info),
                      "PASS" if info == expected else f"Expected: {expected}",
                      "PASS" if r["evidence_valid"] else "INVALID")
    console.print(table)
    matrix = Table(title=f"{field} confusion matrix (exploratory labels)")
    for name in ("Expected / Actual", "True", "False"):
        matrix.add_column(name)
    for e in (True, False):
        matrix.add_row(str(e), str(counts[(e, True)]), str(counts[(e, False)]))
    console.print(matrix)
    console.print(f"Binary decision changed: {changes}; operational errors: {errors}; n={len(results)}")
    for r in results:
        if "actual" in r:
            # No markup parsing of model output.
            console.print(f"Row {r['csv_row']}: {r['actual']['reason']}", markup=False)
    console.print("Exploratory expectations; no production accuracy or deployment claim.")


def report_comparison(arms):
    from rich.console import Console
    from rich.table import Table
    table = Table(title="Schema-only comparison: simulated final concern gate")
    for col in ("Field", "Flag correct", "Binary flips", "Concerns retained", "Benign routed", "Errors"):
        table.add_column(col)
    for field, results in arms.items():
        valid = [r for r in results if "actual" in r]
        concerns = [r for r in valid if not r["expected_informational_only"]]
        benign = [r for r in valid if r["expected_informational_only"]]
        table.add_row(field,
                      f"{sum(r['actual'][field] == r['expected_flag'] for r in valid)}/{len(valid)}",
                      str(sum(not r["actual"]["parent_should_know"] for r in valid)),
                      f"{sum(routes_to_concern(field, r['actual']) for r in concerns)}/{sum(not r['expected_informational_only'] for r in results)}",
                      f"{sum(routes_to_concern(field, r['actual']) for r in benign)}/{sum(r['expected_informational_only'] for r in results)}",
                      str(len(results) - len(valid)))
    Console().print(table)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--db", type=Path, default=Path("datasets/private/echo_replay_7d.sqlite"))
    p.add_argument("--informational", required=True, type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--concern", required=True, type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--field", action="append", choices=tuple(SCHEMAS),
                   help="Repeat for multiple arms; default: informational_only.")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    fields = a.field or ["informational_only"]
    if len(set(fields)) != len(fields):
        p.error("Select each field at most once.")
    if not a.db.resolve().is_relative_to(Path("datasets/private").resolve()) or not a.db.is_file():
        p.error("Select the original replay database inside datasets/private/")
    model = os.getenv("OPENAI_MODEL")
    if not model:
        p.error("Set OPENAI_MODEL to the original replay model.")
    try:
        picks = select_cases(a.csv, a.informational, a.concern)
        cases = read_cases(a.db, picks, model)
    except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
        p.error(str(exc))
    print(json.dumps({"prompt_sha": PROMPT_SHA, "model": model,
                      "cases": len(cases), "info_true": len(a.informational),
                      "info_false": len(a.concern), "calls": len(cases) * len(fields),
                      "schemas": {field: SCHEMAS[field].model_json_schema() for field in fields}},
                     indent=2))
    if a.dry_run:
        return
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        p.error("Set OPENAI_API_KEY.")
    async def all_arms():
        return {field: await run(cases, model, key, field) for field in fields}

    arms = asyncio.run(all_arms())
    path = Path("datasets/private") / f"informational_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        artifact = {"prompt_sha": PROMPT_SHA, "arms": arms}
        if fields == ["informational_only"]:
            artifact["results"] = arms["informational_only"]
        json.dump(artifact, f, ensure_ascii=False, indent=2)
    for field, results in arms.items():
        report(results, field)
    report_comparison(arms)
    print(f"Private artifact: {path}; original replay database unchanged.")


if __name__ == "__main__":
    main()
