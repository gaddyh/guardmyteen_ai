"""Run a synthetic JSON case across its context variants.

Usage: python experiments/run.py experiments/cases/sc01_pos.json
Install Rich separately for this local playground: pip install rich.
"""
import argparse
import asyncio
from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path
import time

import httpx

from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError

ROOT = Path(__file__).resolve().parent


def expand_variants(case):
    """Only list-valued context fields expand; message arrays remain intact."""
    request = case["request"]
    axes = [(key, value) for key, value in request["context"].items()
            if isinstance(value, list)]
    if any(not values for _, values in axes):
        raise ValueError("Variant lists cannot be empty")
    for values in product(*(values for _, values in axes)):
        overrides = dict(zip((key for key, _ in axes), values))
        variant = deepcopy(request)
        variant["context"].update(overrides)
        label = ", ".join(f"{key}={json.dumps(value, ensure_ascii=False)}"
                          for key, value in overrides.items()) or "base"
        yield label, variant


def evidence_matches(expected, evidence_ids):
    """Required evidence must be present; only approved optional IDs may be added."""
    if "required_evidence_ids" in expected:
        required = set(expected["required_evidence_ids"])
        optional = set(expected["optional_evidence_ids"])
    else:
        # Older cases with an exact list continue to work.
        required = set(expected["evidence_message_ids"])
        optional = set()
    actual = set(evidence_ids)
    return (len(actual) == len(evidence_ids)
            and required <= actual <= required | optional)


async def evaluate(case, prompt, provider):
    rows = []
    expected = case["expected"]
    for label, request in expand_variants(case):
        start = time.monotonic()
        try:
            result = await provider.complete(
                prompt=prompt, data=json.dumps(request, ensure_ascii=False)
            )
        except ProviderError as exc:
            rows.append({"variant": label, "error": str(exc)})
            continue
        actual = result.decision.model_dump()
        rows.append({
            "variant": label, "actual": actual, "model": result.model,
            "latency_ms": round((time.monotonic() - start) * 1000),
            "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
            "decision": actual["parent_should_know"] == expected["parent_should_know"],
            "category": actual["category"] == expected["category"],
            "evidence": evidence_matches(expected, actual["evidence_message_ids"]),
        })
    return rows


def confusion_matrix(expected, rows):
    counts = dict(TP=0, FN=0, FP=0, TN=0, errors=0)
    for row in rows:
        if "error" in row:
            counts["errors"] += 1
            continue
        actual = row["actual"]["parent_should_know"]
        counts[("T" if expected == actual else "F") + ("P" if actual else "N")] += 1
    return counts


def show_results(case, rows):
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    console = Console()
    counts = confusion_matrix(case["expected"]["parent_should_know"], rows)
    matrix = Table(title=f"{case['case_id']} — Binary confusion matrix (n={len(rows)-counts['errors']})", show_lines=True)
    matrix.add_column("Ground truth ↓ / Prediction →", style="bold")
    matrix.add_column("Positive", justify="center")
    matrix.add_column("Negative", justify="center")
    def cell(key, color):
        return Text(f"{key}  {counts[key]}", style=f"bold {color}")
    matrix.add_row("Positive", cell("TP", "green"), cell("FN", "red"))
    matrix.add_row("Negative", cell("FP", "red"), cell("TN", "green"))
    console.print(matrix)

    details = Table(title="Variant results")
    for name in ("Variant", "Decision", "Category", "Evidence (required/optional)", "Latency", "Tokens in/out"):
        details.add_column(name)
    def verdict(ok):
        return Text("PASS" if ok else "MISMATCH", style="green" if ok else "yellow")
    for row in rows:
        if "error" in row:
            details.add_row(row["variant"], Text("ERROR", style="red"), "—", "—", "—", "—")
            continue
        actual = row["actual"]
        details.add_row(
            row["variant"],
            Text(str(actual["parent_should_know"]) + " / ") + verdict(row["decision"]),
            Text(str(actual["category"]) + " / ") + verdict(row["category"]),
            Text(", ".join(actual["evidence_message_ids"]) + " / ") + verdict(row["evidence"]),
            f"{row['latency_ms']} ms", f"{row['input_tokens']}/{row['output_tokens']}",
        )
    console.print(details)
    console.print("Expected:", Text(json.dumps(case["expected"], ensure_ascii=False)))
    for row in rows:
        console.print(Text(row["variant"], style="bold"), Text(row["error"] if "error" in row else row["actual"]["reason"]))
    models = sorted({row["model"] for row in rows if "model" in row})
    console.print(f"Models: {', '.join(models) or 'none'} | Operational errors: {counts['errors']}/{len(rows)}")
    console.print("Variants of one root case; not an estimate of production accuracy.")


async def run(case_path, prompt_path, verbose=False):
    case = json.loads(Path(case_path).read_text(encoding="utf-8"))
    if case.get("expected") is None:
        raise SystemExit(f"{case['case_id']}: ground truth pending; not scored")
    prompt = Path(prompt_path).read_text(encoding="utf-8")
    for key in ("OPENAI_API_KEY", "OPENAI_MODEL"):
        if not os.environ.get(key, "").strip():
            raise SystemExit(f"{key} is not configured")
    if verbose:
        print("PROMPT:\n" + prompt)
        for label, request in expand_variants(case):
            print(label + "\n" + json.dumps(request, ensure_ascii=False, indent=2))
    async with httpx.AsyncClient(timeout=60) as client:
        provider = OpenAIProvider(client, api_key=os.environ["OPENAI_API_KEY"],
                                  model=os.environ["OPENAI_MODEL"])
        rows = await evaluate(case, prompt, provider)
    show_results(case, rows)
    if any("error" in row for row in rows):
        return 2
    return 0 if all(row["decision"] and row["category"] and row["evidence"] for row in rows) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, nargs="?", default=ROOT / "cases" / "sc01_pos.json")
    parser.add_argument("--prompt", type=Path, default=ROOT / "prompts" / "private.txt")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    return asyncio.run(run(args.case, args.prompt, args.verbose))


if __name__ == "__main__":
    raise SystemExit(main())
